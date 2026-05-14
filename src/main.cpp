#include <filesystem>
#include <fstream>
#include <iostream>
#include <pcl/common/common.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <tuple>

namespace fs = std::filesystem;

pcl::PointCloud<pcl::PointXYZI>::Ptr loadKittiBin(const fs::path &bin_path) {
  pcl::PointCloud<pcl::PointXYZI>::Ptr pcd(
      new pcl::PointCloud<pcl::PointXYZI>());

  std::ifstream ifs(bin_path, std::ios::binary);
  if (!ifs) {
    std::cerr << "bin file not found: " << bin_path << "\n";
    return pcd;
  }

  float arr[4];
  while (ifs.read(reinterpret_cast<char *>(arr), 4 * sizeof(float))) {
    pcl::PointXYZI point;

    point.x = arr[0];
    point.y = arr[1];
    point.z = arr[2];
    point.intensity = arr[3];

    pcd->push_back(point);
  }

  return pcd;
}

std::tuple<double, double, double> hsv2rgb(double hue) {
  double h = hue / 60.0;
  int sector = (int)h;
  double f = h - sector;
  double r = 0, g = 0, b = 0;
  switch (sector % 6) {
  case 0:
    r = 255;
    g = f * 255;
    b = 0;
    break;
  case 1:
    r = (1 - f) * 255;
    g = 255;
    b = 0;
    break;
  case 2:
    r = 0;
    g = 255;
    b = f * 255;
    break;
  case 3:
    r = 0;
    g = (1 - f) * 255;
    b = 255;
    break;
  case 4:
    r = f * 255;
    g = 0;
    b = 255;
    break;
  case 5:
    r = 255;
    g = 0;
    b = (1 - f) * 255;
    break;
  }
  return {r, g, b};
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " <kitti_root> <sequence>\n";
    std::cerr << "Example: " << argv[0] << " data/kitti 00\n";
    return 1;
  }

  const fs::path kitti_root = argv[1];
  const std::string sequence = argv[2];
  const fs::path first_bin_path =
      kitti_root / "sequences" / sequence / "velodyne" / "000000.bin";

  auto pcd = loadKittiBin(first_bin_path);
  std::cout << "Loaded " << pcd->size() << " points." << std::endl;

  pcl::VoxelGrid<pcl::PointXYZI> vg;
  vg.setInputCloud(pcd);
  vg.setLeafSize(0.2f, 0.2f, 0.2f);

  pcl::PointCloud<pcl::PointXYZI>::Ptr filtered(
      new pcl::PointCloud<pcl::PointXYZI>);
  vg.filter(*filtered);
  std::cout << "Filtered to " << filtered->size() << " points." << std::endl;

  pcl::SACSegmentation<pcl::PointXYZI> sacseg;
  sacseg.setInputCloud(filtered);
  sacseg.setModelType(pcl::SACMODEL_PLANE);
  sacseg.setMethodType(pcl::SAC_RANSAC);
  sacseg.setMaxIterations(100);
  sacseg.setDistanceThreshold(0.3);

  pcl::PointIndices::Ptr indices(new pcl::PointIndices);
  pcl::ModelCoefficients::Ptr coefs(new pcl::ModelCoefficients);
  sacseg.segment(*indices, *coefs);

  pcl::ExtractIndices<pcl::PointXYZI> extind;
  extind.setInputCloud(filtered);
  extind.setIndices(indices);
  extind.setNegative(true);

  pcl::PointCloud<pcl::PointXYZI>::Ptr non_ground(
      new pcl::PointCloud<pcl::PointXYZI>);
  extind.filter(*non_ground);
  std::cout << "Non-ground has " << non_ground->size() << " points."
            << std::endl;

  pcl::search::KdTree<pcl::PointXYZI>::Ptr kdtree(
      new pcl::search::KdTree<pcl::PointXYZI>);
  kdtree->setInputCloud(non_ground);

  pcl::EuclideanClusterExtraction<pcl::PointXYZI> ece;
  ece.setInputCloud(non_ground);
  ece.setClusterTolerance(0.5);
  ece.setMinClusterSize(10);
  ece.setMaxClusterSize(25000);
  ece.setSearchMethod(kdtree);

  std::vector<pcl::PointIndices> clusters;
  ece.extract(clusters);
  std::cout << clusters.size() << " clusters found." << std::endl;

  pcl::visualization::PCLVisualizer vis("LiDAR Clusters");
  vis.setBackgroundColor(0, 0, 0);

  for (size_t i = 0; i < clusters.size(); ++i) {
    pcl::PointIndices &cluster = clusters[i];
    pcl::PointCloud<pcl::PointXYZI>::Ptr cluster_cloud(
        new pcl::PointCloud<pcl::PointXYZI>);
    for (auto idx : cluster.indices) {
      cluster_cloud->push_back(non_ground->points[idx]);
    }

    double hue = (360.0 / clusters.size()) * (i + 0.5);
    auto [r, g, b] = hsv2rgb(hue);

    pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZI>
        color_handler(cluster_cloud, r, g, b);

    vis.addPointCloud(cluster_cloud, color_handler,
                      "cloud_" + std::to_string(i));

    pcl::PointXYZI min_pt, max_pt;
    pcl::getMinMax3D(*cluster_cloud, min_pt, max_pt);

    vis.addCube(min_pt.x, max_pt.x, min_pt.y, max_pt.y, min_pt.z, max_pt.z,
                r / 255.0, g / 255.0, b / 255.0, "cube_" + std::to_string(i));
    vis.setShapeRenderingProperties(
        pcl::visualization::PCL_VISUALIZER_REPRESENTATION,
        pcl::visualization::PCL_VISUALIZER_REPRESENTATION_WIREFRAME,
        "cube_" + std::to_string(i));

    // std::cout << "[Cluster " << i << "] " << cluster_cloud->size()
    //           << " points, " << "box dimensions: x=" << max_pt.x - min_pt.x
    //           << " y=" << max_pt.y - min_pt.y << " z=" << max_pt.z - min_pt.z
    //           << "\n";
  }
  vis.spin();

  return 0;
}
