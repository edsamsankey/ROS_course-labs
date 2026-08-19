# turtlebot3 simulations

## Install Dependencies

    $ sudo apt install ros-humble-gazebo-*

    Install Cartographer
    [Remote PC]

    $ sudo apt install ros-humble-cartographer
    $ sudo apt install ros-humble-cartographer-ros

    Install Navigation2
    [Remote PC]

    $ sudo apt install ros-humble-navigation2
    $ sudo apt install ros-humble-nav2-bringup

Install TurtleBot3 Packages

Install the required TurtleBot3 Packages.

[Remote PC]

$ source /opt/ros/humble/setup.bash
$ mkdir -p ~/turtlebot3_ws/src
$ cd ~/turtlebot3_ws/src/
$ git clone -b humble https://github.com/ROBOTIS-GIT/DynamixelSDK.git
$ git clone -b humble https://github.com/ROBOTIS-GIT/turtlebot3_msgs.git
$ git clone -b humble https://github.com/ROBOTIS-GIT/turtlebot3.git
$ sudo apt install python3-colcon-common-extensions
$ cd ~/turtlebot3_ws
$ colcon build --symlink-install
$ echo 'source ~/turtlebot3_ws/install/setup.bash' >> ~/.bashrc
$ source ~/.bashrc

Environment Configuration

    Setup your ROS environment for the Remote PC.
    [Remote PC]

    $ echo 'source /usr/share/gazebo/setup.sh' >> ~/.bashrc
    $ echo 'source /opt/ros/humble/setup.bash' >> ~/.bashrc
    $ source ~/.bashrc


## Follow gazebo simulation 

  follow the steps on[ this page](https://emanual.robotis.com/docs/en/platform/turtlebot3/simulation/#gazebo-simulation)

## SLAM Simulation
  follow the steps on [this page](https://emanual.robotis.com/docs/en/platform/turtlebot3/slam_simulation/)

## nvigation sim
  follow the final steps on [this page](https://emanual.robotis.com/docs/en/platform/turtlebot3/nav_simulation/)

## submission
pls upload a small 10s video of screenrecording with gazebo and rviz seen and the rover mooving autonomously to goal pose
