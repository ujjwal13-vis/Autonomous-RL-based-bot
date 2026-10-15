"""Single-process Gymnasium environment for ROS 2 Humble / Gazebo Classic.

Owns SLAM launch lifecycle; use an isolated ROS domain and no other cmd_vel writer.
"""
import os
import signal
import subprocess
import time
from pathlib import Path
import gymnasium as gym
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped
from tf2_msgs.msg import TFMessage
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid, Odometry
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformListener, TransformException
from .features import scan_features, known_keys, local_patch, yaw


class MappingEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, max_steps=500, step_seconds=1., log_dir='runs'):
        super().__init__()
        self.action_space = gym.spaces.Box(-1., 1., (2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-1., 1., (161,), dtype=np.float32)
        self.max_steps, self.step_seconds = max_steps, step_seconds
        self.log_dir = Path(log_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.owns_context = not rclpy.ok()
        if self.owns_context:
            rclpy.init()
        self.node = Node('active_slam_rl_env')
        self.node.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.pub = self.node.create_publisher(Twist, '/cmd_vel', 10)
        self.scan = self.odom = self.grid = None
        self.count = {'scan': 0, 'odom': 0, 'map': 0}
        self.received = {}
        self.count.update({'slam_pose': 0, 'map_tf': 0})
        self.node.create_subscription(PoseWithCovarianceStamped, '/slam_toolbox/pose',
            lambda m: self._receive('slam_pose', m), qos_profile_sensor_data)
        self.node.create_subscription(TFMessage, '/tf',
            lambda m: [self._receive('map_tf', t) for t in m.transforms
                       if t.header.frame_id.lstrip('/') == 'map'
                       and t.child_frame_id.lstrip('/') == 'odom'], qos_profile_sensor_data)
        self.node.create_subscription(LaserScan, '/scan', lambda m: self._receive('scan', m), qos_profile_sensor_data)
        self.node.create_subscription(Odometry, '/odom', lambda m: self._receive('odom', m), 10)
        self.map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_sub = self.node.create_subscription(OccupancyGrid, '/map', lambda m: self._receive('map', m), self.map_qos)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self.node)
        self.reset_client = self.node.create_client(Empty, '/reset_world')
        self.slam = self.slam_log = None
        self.episode = 0
        self.previous = np.zeros(2, dtype=np.float32)

    def _receive(self, name, msg):
        setattr(self, {'map': 'grid'}.get(name, name), msg)
        self.count[name] += 1
        self.received[name] = time.monotonic()

    def _spin_until(self, condition, timeout=30.):
        deadline = time.monotonic() + timeout
        while not condition():
            if self.slam is not None and self.slam.poll() is not None:
                raise RuntimeError('SLAM exited; inspect runs/slam_episode_*.log')
            if time.monotonic() > deadline:
                self._command(0., 0.)
                ages = {k: round(time.monotonic()-v, 2) for k, v in self.received.items()}
                try:
                    self._pose()
                    pose_status = 'available'
                except TransformException as error:
                    pose_status = str(error)
                raise TimeoutError(
                    f'counts={self.count}; ages_seconds={ages}; '
                    f'map_publishers={self.node.count_publishers("/map")}; '
                    f'map_to_base={pose_status}; '
                    f'slam_pid={self.slam.pid if self.slam else None}; '
                    f'sim_time={self.node.get_clock().now().nanoseconds/1e9:.2f}')
            rclpy.spin_once(self.node, timeout_sec=.05)

    def _command(self, linear, angular):
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(linear), float(angular)
        self.pub.publish(cmd)

    def _stop_slam(self):
        if self.slam is not None:
            if self.slam.poll() is None:
                os.killpg(self.slam.pid, signal.SIGINT)
                try:
                    self.slam.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(self.slam.pid, signal.SIGKILL)
                    self.slam.wait(timeout=5)
            self.slam = None
        if self.slam_log is not None:
            self.slam_log.close()
            self.slam_log = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._command(0., 0.)
        self._stop_slam()
        # Multiple SLAM publishers would contaminate episode reward and TF.
        self._spin_until(lambda: self.node.count_publishers('/map') == 0, timeout=30.)
        if not self.reset_client.wait_for_service(timeout_sec=20.):
            raise RuntimeError('Missing /reset_world. Start sim.launch.py (Gazebo Classic) first.')
        future = self.reset_client.call_async(Empty.Request())
        self._spin_until(future.done)
        if future.exception() is not None:
            raise future.exception()
        # Drain old messages, then require fresh scan and odom after settling.
        settle = time.monotonic() + 1.
        self._spin_until(lambda: time.monotonic() >= settle)
        before = self.count.copy()
        self._spin_until(lambda: self.count['scan'] > before['scan'] and self.count['odom'] > before['odom'])
        # Destroy/recreate transient map subscription to discard previous publisher history.
        self.node.destroy_subscription(self.map_sub)
        self.grid = None
        self.tf.clear()
        self.map_sub = self.node.create_subscription(OccupancyGrid, '/map', lambda m: self._receive('map', m), self.map_qos)
        self.episode += 1
        self.slam_log = open(self.log_dir/f'slam_episode_{self.episode:05d}.log', 'w')
        config = str(Path(__file__).resolve().parents[1]/'slam.yaml')
        self.slam = subprocess.Popen(['ros2', 'launch', 'slam_toolbox', 'online_async_launch.py',
                                     'use_sim_time:=true', f'slam_params_file:={config}'],
                                    stdout=self.slam_log, stderr=subprocess.STDOUT, start_new_session=True)
        self._spin_until(self._ready, timeout=45.)
        self.seen = known_keys(self.grid)
        self.initial_area = len(self.seen)*self.grid.info.resolution**2
        self.steps, self.idle_steps, self.added_area = 0, 0, 0.
        self.previous[:] = 0.
        self.last_observation = self._observation()
        return self.last_observation.copy(), {'initial_known_area_m2': self.initial_area}

    def _pose(self):
        # Use the latest bounded SLAM map correction and current odometry.
        # This is an estimate: their timestamps need not coincide.
        correction = self.tf.lookup_transform('map', 'odom', rclpy.time.Time())
        stamp = correction.header.stamp.sec + correction.header.stamp.nanosec/1e9
        age = self.node.get_clock().now().nanoseconds/1e9 - stamp
        if age > 15. or age < -1.:
            raise TransformException(f'Map correction age outside bounds: {age:.2f}s')
        if self.odom is None:
            raise TransformException('No odometry')
        if self.odom.header.frame_id != 'odom' or self.odom.child_frame_id != 'base_link':
            raise TransformException('Expected odometry frames odom -> base_link')
        t = correction.transform
        odom_pose = self.odom.pose.pose
        angle = yaw(t.rotation)
        c, sn = np.cos(angle), np.sin(angle)
        x = t.translation.x + c*odom_pose.position.x - sn*odom_pose.position.y
        y = t.translation.y + sn*odom_pose.position.x + c*odom_pose.position.y
        heading = angle + yaw(odom_pose.orientation)
        return float(x), float(y), float(np.arctan2(np.sin(heading), np.cos(heading)))

    def _ready(self):
        if self.scan is None or self.odom is None or self.grid is None:
            return False
        if any(time.monotonic()-self.received.get(k, 0) > 3. for k in ('scan', 'odom', 'map')):
            return False
        try:
            self._pose()
            return True
        except TransformException:
            return False

    def _observation(self):
        scan, _ = scan_features(self.scan.ranges, self.scan.range_min, self.scan.range_max)
        patch = local_patch(self.grid, *self._pose())
        v = self.odom.twist.twist
        return np.concatenate([scan, patch, np.clip([v.linear.x/.2, v.angular.z/.6], -1, 1), self.previous]).astype(np.float32)

    def step(self, action):
        try:
            result = self._step(action)
            self.last_observation = result[0].copy()
            result[4]['data_timeout'] = False
            return result
        except TimeoutError as error:
            self._command(0., 0.)
            self.steps += 1
            self.node.get_logger().warning(f'Data timeout; resetting episode: {error}')
            info = {'new_area_m2': 0., 'episode_added_area_m2': self.added_area,
                    'known_area_m2': self.initial_area+self.added_area,
                    'safety_termination': False, 'steps': self.steps,
                    'data_timeout': True}
            return self.last_observation.copy(), 0., False, True, info

    def _step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError('Action must be two finite numbers')
        action = np.clip(action, -1, 1)
        linear, angular = .1*(action[0]+1.), .6*action[1]
        before = self.count.copy()
        start = self.node.get_clock().now().nanoseconds/1e9
        deadline = time.monotonic() + 15.
        near_obstacle = False
        try:
            while self.node.get_clock().now().nanoseconds/1e9 - start < self.step_seconds:
                if time.monotonic() > deadline:
                    raise TimeoutError('Gazebo clock stopped advancing')
                if not self._ready():
                    self._command(0., 0.)
                    self._spin_until(self._ready, timeout=10.)
                _, minimum = scan_features(self.scan.ranges, self.scan.range_min, self.scan.range_max)
                if minimum < .34:
                    near_obstacle = True
                    break
                self._command(linear, angular)
                rclpy.spin_once(self.node, timeout_sec=.03)
        finally:
            self._command(0., 0.)
        # Reward only a newly delivered map; never silently reuse stale episode data.
        self._spin_until(lambda: self.count['scan'] > before['scan'] and
                         self.count['odom'] > before['odom'] and
                         self.count['map'] > before['map'] and self._ready(), timeout=10.)
        _, minimum = scan_features(self.scan.ranges, self.scan.range_min, self.scan.range_max)
        near_obstacle = near_obstacle or minimum < .34
        keys = known_keys(self.grid)
        area = len(keys-self.seen)*self.grid.info.resolution**2
        self.seen.update(keys)
        self.added_area += area
        self.steps += 1
        self.idle_steps = self.idle_steps+1 if area < .005 else 0
        reward = 5.*min(area, 1.) - .03 - .02*abs(angular)
        if minimum < .6:
            reward -= .1
        if near_obstacle:
            reward -= 5.
        self.previous = action
        terminated = near_obstacle
        truncated = self.steps >= self.max_steps or self.idle_steps >= 60
        info = {'new_area_m2': area, 'episode_added_area_m2': self.added_area,
                'known_area_m2': len(self.seen)*self.grid.info.resolution**2,
                'safety_termination': near_obstacle, 'steps': self.steps}
        return self._observation(), float(reward), terminated, truncated, info

    def close(self):
        self._command(0., 0.)
        self._stop_slam()
        self.node.destroy_node()
        if self.owns_context and rclpy.ok():
            rclpy.shutdown()
