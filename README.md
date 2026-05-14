# LiDAR Perception Pipeline

3D object detection pipeline on KITTI LiDAR data built with C++17 and PCL.

![Visualization](assets/vis.png)

## Pipeline

1. Load KITTI Velodyne `.bin` frames into `pcl::PointXYZI`
2. Voxel grid downsampling (leaf size 0.2 m)
3. Ground plane removal via RANSAC
4. Euclidean cluster extraction
5. AABB bounding box per cluster
6. Interactive 3D visualization — colored clusters + wireframe boxes

## Dependencies

- CMake 3.20+
- PCL 1.x — `sudo apt install libpcl-dev`

## Build

```bash
mkdir build && cd build
cmake .. && make -j$(nproc)
```

## Usage

```bash
./lidar_perception <kitti_root> <sequence>
# example:
./lidar_perception data/kitti 00
```

Expects the standard KITTI odometry layout:

```
<kitti_root>/sequences/<sequence>/velodyne/000000.bin
```
