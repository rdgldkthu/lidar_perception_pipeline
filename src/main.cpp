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

  for (size_t i = 0; i < clusters.size(); ++i) {
    pcl::PointIndices &cluster = clusters[i];
    pcl::PointCloud<pcl::PointXYZI>::Ptr cluster_cloud(
        new pcl::PointCloud<pcl::PointXYZI>);
    for (auto idx : cluster.indices) {
      cluster_cloud->push_back(non_ground->points[idx]);
    }
    pcl::PointXYZI min_pt, max_pt;
    pcl::getMinMax3D(*cluster_cloud, min_pt, max_pt);

    std::cout << "[Cluster " << i << "] " << cluster_cloud->size()
              << " points, " << "box dimensions: x=" << max_pt.x - min_pt.x
              << " y=" << max_pt.y - min_pt.y << " z=" << max_pt.z - min_pt.z
              << "\n";
  }

  return 0;
}
