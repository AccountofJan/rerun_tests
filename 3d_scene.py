#!/usr/bin/env python3
"""
multi_camera_rgbd_to_pointcloud.py

Usage:
    python multi_camera_rgbd_to_pointcloud.py \
        --colors cam0_rgb.png cam1_rgb.png cam2_rgb.png \
        --depths cam0_depth.png cam1_depth.png cam2_depth.png \
        --poses cam0_pose.txt cam1_pose.txt cam2_pose.txt \
        --intrinsics cam0_intr.txt cam1_intr.txt cam2_intr.txt
"""

import json
import os
import re
from scene_utils import *

import argparse
import numpy as np
from numpy.linalg import svd
import imageio
import rerun as rr

#################################
# MAIN:
#################################
def main():
    dataset_path = os.path.abspath(os.path.join(os.path.dirname( __file__ ), '..', "HOGraspNet", "data"))
    parser = argparse.ArgumentParser(description='Generates pointcloud from RGBD data')
    parser.add_argument('--sample', type=int, default=0, help='which data sample to load from the dataset')
    parser.add_argument("--trial", type=int, default=0, help="which trial to use from the chosen sample")
    parser.add_argument("--path", type=str, default="", help="manually define path to data sample")
    parser.add_argument("--num_views", type=int, default=3, help="define how many of the three views to use to generate scene")
    parser.add_argument("--filter", action="store_true", help="Turns on PC cleaning method")
    parser.add_argument("--sam", action="store_true", help="turns on sam mask")
    parser.add_argument("--test_da", action="store_true", help="testing predictions from da3")

    args = parser.parse_args()

    # --- Step 1: Setup scene ---
    # --- 1.0 Load Data: ---
    rr.init("Image to point cloud", spawn=True)
    
    i = 0 #counter to track different cams
    rr.set_time("frame_idx", sequence=0)#load scene at frame 0

    sequences = os.listdir(os.path.join(dataset_path, "source_data")) 
    sequences.sort()

    sequence = sequences[args.sample]

    # Build the folder paths:
    source_folder = os.path.join(dataset_path, "source_data", sequence, f"trial_{args.trial}", "rgb")
    depth_folder = os.path.join(dataset_path, "source_data", sequence, f"trial_{args.trial}", "depth") 
    rgb_crop_folder = os.path.join(dataset_path, "source_augmented", sequence, f"trial_{args.trial}", "rgb_crop")
    annotation_folder = os.path.join(dataset_path, "labeling_data", sequence, f"trial_{args.trial}", "annotation" )
    mask_folder = os.path.join(dataset_path, "extra_data", sequence, f"trial_{args.trial}")
    cameras = os.listdir(source_folder)

    #to build the scene, we first need to find a frame that was saved across all cameras:
    print("num_cams")
    num_cams = len(cameras)
    all_frame_nr = []

    for cam in cameras:
        frames_path = os.path.join(source_folder, cam) #go into the frames folder of the specified cam
        frames = os.listdir(frames_path)
        for s in frames:
            all_frame_nr.extend(map(int, re.findall(r'\d+', s)))#get all frame numbers from all cameras

    values, counts = np.unique(all_frame_nr, return_counts=True)

    #TODO set this to work with num cam
    matching_frame_idx = np.argwhere(counts==num_cams)[0]
    matching_frame_nr = values[matching_frame_idx].item()

    print("found frame nr in all views: ", matching_frame_nr)
    points_per_scene = {}

    obj_loaded = False # only load object once
    first_pass = True

    #insert fake camera for first pass to correct scene orientation
    cameras.insert(0, cameras[0])
    for subject in cameras:
        frames_path = os.path.join(source_folder, subject) #go into the frames folder of the specified cam
        frames = os.listdir(frames_path)

        # define all necessary paths
        rgb_path = os.path.join(source_folder, subject, f"{subject}_{matching_frame_nr}.jpg")
        rgb_crop_path = os.path.join(rgb_crop_folder, subject, f"{subject}_{matching_frame_nr}.jpg")
        depth_path = os.path.join(depth_folder, subject, f"{subject}_{matching_frame_nr}.png")
        mask_path = os.path.join(mask_folder, "hand_mask", subject, f"{subject}_{matching_frame_nr}.png")
        new_mask_path = os.path.join(mask_folder, "hand_mask", subject, f"test_{i}.png")
        mask_path_obj = os.path.join(mask_folder, "obj_mask", subject, f"{subject}_{matching_frame_nr}.png")
        
        #TODO get this from SAM in PC script
        ground_mask_path = os.path.join("data/ground_test_0.png/")
        
        annotations_path = os.path.join(annotation_folder, subject, f"{subject}_{matching_frame_nr}.json")
        with open(annotations_path, 'r',  encoding="utf-8-sig") as f:
            # Parsing the JSON file into a Python dictionary
            annotations = json.load(f)

        # load images
        rgb = imageio.v3.imread(rgb_path).astype(np.uint8)
        rgb_crop = imageio.v3.imread(rgb_crop_path).astype(np.uint8)
        depth = imageio.v3.imread(depth_path)
        mask = imageio.v3.imread(mask_path)
        obj_mask = imageio.v3.imread(mask_path_obj)
        ground_mask = imageio.v3.imread(ground_mask_path)

        if args.test_da:
            rgb = imageio.v3.imread(f"data/rgb/{subject}/{i}.png").astype(np.uint8)
            depth = np.load(f"data/depth/{subject}/depth_{i}.npy")
        
        # masks are for cropped images, upscale to full image
        if not args.test_da:
            full_mask, obj_mask = generate_full_mask(rgb, rgb_crop, mask, obj_mask)

        if args.test_da:
            full_mask = np.zeros_like(depth)
            obj_mask = np.zeros_like(depth)

            print("debug object mask shape:", obj_mask.shape)
        
        if args.sam:
            full_mask = imageio.v3.imread(new_mask_path)
        
        #get camera params:
        M_extrinsic = load_extrinsics(annotations)
        if subject=="mas":
            M_extrinsic_mas = M_extrinsic
        fx, fy, cx, cy, M_intrinsic = load_intrinsics(annotations)

        #--- 2.2 load object: --
        if args.test_da:
            # TODO: get this from actual DA output
            extrinsics = [
                np.array([
                    [-4.4839573e-01,  7.2382698e-03,  8.9380580e-01, -4.2064637e-01],
                    [ 5.9175760e-01,  7.5184494e-01,  2.9077855e-01, -1.4451805e-01],
                    [-6.6989863e-01,  6.5930021e-01, -3.4140742e-01,  9.5984203e-01],
                ], dtype=np.float32),

                np.array([
                    [ 9.9999994e-01,  1.8732422e-05, -3.6071215e-04,  1.0316111e-03],
                    [-1.8721003e-05,  1.0000000e+00,  3.1662559e-05, -1.8021946e-04],
                    [ 3.6071273e-04, -3.1655800e-05,  9.9999994e-01,  1.0605436e-05],
                ], dtype=np.float32),

                np.array([
                    [-9.3325949e-01,  3.1842414e-02, -3.5778826e-01,  2.9171154e-01],
                    [-3.8491932e-03,  9.9511933e-01,  9.8603837e-02, -5.9318700e-04],
                    [ 3.5918182e-01,  9.3400180e-02, -9.2858207e-01,  1.1086153e+00],
                ], dtype=np.float32),          
            ]

            extrinsics = [np.vstack([E, [0., 0., 0., 1.]]) for E in extrinsics]
            M_extrinsic = extrinsics[i]

            intrinsics = [
                np.array([
                    [264.40198,   0.     , 259.],
                    [  0.     , 255.42595, 147.],
                    [  0.     ,   0.     ,   1.],
                ], dtype=np.float32),

                np.array([
                    [266.30972,   0.     , 259.],
                    [  0.     , 258.13052, 147.],
                    [  0.     ,   0.     ,   1.],
                ], dtype=np.float32),

                np.array([
                    [257.68558,   0.     , 259.],
                    [  0.     , 249.40625, 147.],
                    [  0.     ,   0.     ,   1.],
                ], dtype=np.float32),               
            ]

            M_intrinsic = intrinsics[i]
            fx = M_intrinsic[0, 0]
            fy = M_intrinsic[1, 1]
            cx = M_intrinsic[0, 2]
            cy = M_intrinsic[1, 2]



        # HOGrasp seems to do cam_2_world
        M_extrinsic = np.linalg.inv(M_extrinsic)
        
        # TODO assuming that the scene is loaded only once, the hand handling was moved down
        # points = load_hand(fx, fy)

        # --- 1.2 Generate point clouds ---
        # 1. Back-project cam depth → 3D in camera frame
        #TODO maybe turn this around to be args.GT 
        depth_scale = 0.001
        if args.test_da:
            depth_scale = 1
        
        if first_pass:
            #get pts of person and ground
            pts_person, pts_ground = depth_to_points(depth, full_mask, ground_mask, fx, fy, cx, cy, depth_scale, first_pass)
            
            #convert the point to world scale
            pts_person =  (M_extrinsic[:3,:3] @ pts_person.T).T + M_extrinsic[:3,3]
            pts_ground = (M_extrinsic[:3,:3] @ pts_ground.T).T + M_extrinsic[:3,3]
            plane = fit_plane(pts_ground.T)

            #log_plane_from_normal(plane)
            #rr.log(f"/world/test/points_ground", rr.Points3D(pts_ground, radii=0.002))

            #given ground and origin plane, calculate necessary rotation:
            axis, angle = calc_angle(plane)
            q = quat_from_axis_angle(axis, angle)
            
            q = np.roll(q, -1)# adjust to scipy/rerun [x,y,z,w] format

            rotation = R.from_quat(q).as_matrix()

            #map person center onto the ground plane
            #to calculate the translation, we'll get the center of the person and
            # the ground height after rotation (rerun does translation after rotation anyway)
            pts_ground = (rotation @ pts_ground.T).T
            pts_person = (rotation @ pts_person.T).T 

            person_center = np.mean(pts_person, axis=0)
            average_ground_height = np.mean(pts_ground, axis=0)[1]

            new_origin = np.array([person_center[0], average_ground_height, person_center[2]])
            
            #rr.log(f"/world/new_origin", rr.Points3D(new_origin, radii=0.002))
            translation = -new_origin

            set_update_extrinsics(rotation, translation)

        else:
            pts_cam, valid_scene, pix_scene, pts_masked = depth_to_points(depth, full_mask, obj_mask, fx, fy, cx, cy, depth_scale)
            if args.filter:
                pts_masked, pts_cam, pix_scene = expand_masked_pointcloud_lowmem(pts_cam, valid_scene, pix_scene, pts_masked, radius=0.03, return_scene_remaining=True)

        if first_pass:
            #reset the for loop
            print("resetting loop")
            first_pass = False
            continue
        
        # --- 1.3 Setup Cameras and Views ---
        rr.log("/", rr.ViewCoordinates.RDF)

        # first, apply adjustment to correct scene alignment
        rr.log(
            f"world/test",
            rr.Transform3D(
                translation=extrinsics_update[:3,3],
                mat3x3=extrinsics_update[:3, :3],
                axis_length=0.1
            )
        )
        
        #by logging transform to /cam, all points that inherit it are also transformed to that cameras basis
        rr.log(
            f"world/test/cam_{i}",
            rr.Transform3D(
                translation=M_extrinsic[:3, 3],
                mat3x3=M_extrinsic[:3, :3],
                axis_length=0.1
            )
        )

        #visualize the camera position
        h,w = rgb.shape[:2]
        rr.log(
            f"world/test/cam_{i}/pinhole",
            rr.Pinhole(
                image_from_camera=M_intrinsic,
                width=w,
                height=h
            )
        )

        #visualize the point cloud from image i
        #TODO make the object render for every frame in a sequence

        colors = rgb.reshape(-1, 3)[valid_scene.reshape(-1)]
        
        if args.filter:
            # outlier removal by checking number of neighbors
            pts_cam, pts_cam_removed, kept_indices = filter_radius_outlier(pts_cam, nb_points=16, radius=0.05)
            pts_masked = np.concatenate([pts_masked, pts_cam_removed], axis=0)
            
            # create a new color mask to fit the points:
            pix_filt = pix_scene[kept_indices]

            valid_filt = np.zeros_like(valid_scene, dtype=bool)
            valid_filt[pix_filt[:, 0], pix_filt[:, 1]] = True

            colors = rgb.reshape(-1, 3)[valid_filt.reshape(-1)]

        # log points:
        #points in world frame:
        #pts_cam_test = (M_extrinsic[:3,:3] @ pts_cam.T).T + M_extrinsic[:3,3] 
        #pts_cam_test = (extrinsics_update[:3,:3] @ pts_cam_test.T).T + extrinsics_update[:3,3]

        #rr.log(f"/world/points_{i}", rr.Points3D(pts_cam_test, radii=0.002, colors=colors))
        red = np.array([[255,0,0]])
        rr.log(f"/world/test/cam_{i}/points", rr.Points3D(pts_cam, radii=0.002, colors=colors))
        rr.log(f"/world/test/cam_{i}/points_masked", rr.Points3D(pts_masked, radii=0.002, colors=red))

        i+=1#increment cam counter

    print("[INFO]: Logged scene point cloud to Rerun.")
    
    #TODO I think its best to load the scene once and then only track the hand (and object)
    #--- 2. Hand & Object trajectory: ---
    #--- 2.1 load trajectory: ---
    hand_traj = np.load("data/hand_trajectory.npy")
    
    len_traj = hand_traj.shape[0]
    for i in range(len_traj):
        rr.set_time("frame_idx", sequence=i)
        pts_hand = hand_traj[i]
        #hand = rr.log(f"/world/test/cam_{0}/hand", rr.Points3D(pts_hand, radii=0.005))
        pts_hand = (M_extrinsic_mas[:3,:3] @ pts_hand.T).T + M_extrinsic_mas[:3,3]
        pts_hand = (extrinsics_update[:3,:3] @ pts_hand.T).T + extrinsics_update[:3,3]
        hand = rr.log(f"/world/hand", rr.Points3D(pts_hand, radii=0.005))

    #--- 2.2 object trajectory: ---
    obj_path, scale = load_obj(dataset_path, annotations)

    frame_annotations = os.listdir(os.path.join(annotation_folder, "mas"))
    frame_annotations.sort(key=lambda f: int(f.split('_')[1].split('.')[0]))

    for i in range(len(frame_annotations)):
        frame_annotation_path = os.path.join(annotation_folder, "mas", frame_annotations[i])
        with open(frame_annotation_path, 'r',  encoding="utf-8-sig") as f:
            # Parsing the JSON file into a Python dictionary
            annotations = json.load(f)
        
        obj_pose = np.array(annotations["object"]["6D_pose_per_cam"])
        obj_pose[:3,3] = 0.01 * obj_pose[:3,3]

        rr.set_time("frame_idx", sequence=i)
        rr.log(
            "world/cam_0/asset",
            rr.Transform3D(
                scale=[scale, scale, scale],
                translation=obj_pose[:3, 3],
                mat3x3=obj_pose[:3, :3],
            )
        )
        rr.log("world/cam_0/asset/object", rr.Asset3D(path=obj_path))

if __name__ == "__main__":
    main()