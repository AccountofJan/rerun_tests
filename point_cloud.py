import numpy as np
import rerun as rr
import os

dataset_path = os.path.abspath(os.path.join(os.path.dirname( __file__ ), '..', "dataset", "data"))

rr.init("Image to point cloud", spawn=True)
load_path = "/home/janrogge/Documents/uni_mount/matcher/output.npz"

data = np.load(load_path, allow_pickle=True)

rr.log("/", rr.ViewCoordinates.RDF)
i = 0
for key in data["points"].item().keys():
    cur_points = data["points"].item()[key]
    pts_cam, colors, M_extrinsic, M_intrinsic = cur_points

    print(pts_cam.shape)
    print(colors.shape)

    #by logging transform to /cam, all points that inherit it are also transformed to that cameras basis
    rr.log(
        f"world/cam_{i}",
        rr.Transform3D(
            translation=M_extrinsic[:3, 3],
            mat3x3=M_extrinsic[:3, :3],
            axis_length=0.1
        )
    )

    #visualize the point cloud from image i
    #TODO make the object render for every frame in a sequence
    rr.log(f"/world/points{i}", rr.Points3D(pts_cam, radii=0.002, colors=colors))

    i+= 1

hand_traj = data["hand"]
len_traj = hand_traj.shape[0]
for i in range(len_traj):
    rr.set_time("frame_idx", sequence=i)
    pts_hand = hand_traj[i]
    hand = rr.log(f"/world/hand", rr.Points3D(pts_hand, radii=0.005))

#M_extrinsic = data["extrinsic"]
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




