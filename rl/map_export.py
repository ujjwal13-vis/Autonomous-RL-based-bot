"""Export a ROS OccupancyGrid as a ROS map_server PGM/YAML pair."""
import json
from pathlib import Path
import numpy as np
from .features import yaw


def save_occupancy_map(grid, output_stem):
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    image_path = stem.with_suffix('.pgm')
    yaml_path = stem.with_suffix('.yaml')
    width, height = grid.info.width, grid.info.height
    cells = np.asarray(grid.data)
    if width <= 0 or height <= 0 or cells.size != width*height:
        raise ValueError('Invalid OccupancyGrid dimensions')
    cells = cells.reshape(height, width)
    # Trinary map convention: 0=occupied, 254=free, 205=unknown.
    pixels = np.where(cells < 0, 205,
                      np.where(cells >= 65, 0,
                               np.where(cells <= 19, 254, 205))).astype(np.uint8)
    image_path.write_bytes(f'P5\n{width} {height}\n255\n'.encode() +
                           np.flipud(pixels).tobytes())
    origin = grid.info.origin
    yaml_path.write_text(
        f'image: {json.dumps(image_path.name)}\n'
        f'resolution: {grid.info.resolution}\n'
        f'origin: [{origin.position.x}, {origin.position.y}, {yaw(origin.orientation)}]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\nmode: trinary\n')
    return image_path, yaml_path
