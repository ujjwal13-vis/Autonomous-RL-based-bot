Active SLAM Area Mapping Bot

So basically what I wanted to do with this project was build a bot that could move around in an unknown environment, figure out its surroundings and generate a map of the area all by itself.

I started off by creating a four-wheeled bot in Gazebo using ROS 2 Humble and added a simulated laser sensor to it so that it could detect obstacles. For the mapping part, I used SLAM Toolbox, which basically takes the sensor and odometry data and keeps building the map as the bot moves around.

Now, the interesting part for me was figuring out how to make the bot decide where to go on its own. For that, I used Reinforcement Learning, specifically PPO. The logic here is pretty simple, every time the bot discovers a new area, I reward it, and if it gets too close to an obstacle, I end the episode. So over multiple training episodes, the bot learns how to explore its surroundings. I used Gymnasium to create the training environment and Stable-Baselines3 to implement PPO.

After a lot of training, tweaking rewards, debugging and watching my bot go around in circles, I managed to get it to discover around 39.65 m² of new map area in one of my evaluation runs.

As of now, I have implemented everything in simulation, but eventually I would like to get this running on an actual physical bot.

In a single line it is just some robotics, reinforcement learning and SLAM together, and after spending an ungodly amount of time debugging, voila! there it is.
