import numpy as np

from lidar3d.sequence import oxts_poses, read_tracklets, tracklet_corners

TRACKLETS = """<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<boost_serialization signature="serialization::archive" version="9">
<tracklets class_id="0" tracking_level="0" version="0">
  <count>1</count>
  <item_version>1</item_version>
  <item class_id="1" tracking_level="0" version="1">
    <objectType>Car</objectType>
    <h>1.5</h><w>1.6</w><l>4.0</l>
    <first_frame>3</first_frame>
    <poses class_id="2" tracking_level="0" version="0">
      <count>2</count>
      <item_version>2</item_version>
      <item><tx>10</tx><ty>2</ty><tz>-1.7</tz><rx>0</rx><ry>0</ry><rz>0.5</rz></item>
      <item><tx>11</tx><ty>2</ty><tz>-1.7</tz><rx>0</rx><ry>0</ry><rz>0.5</rz></item>
    </poses>
  </item>
</tracklets>
</boost_serialization>
"""


def test_tracklets_and_corners(tmp_path):
    path = tmp_path / "tracklet_labels.xml"
    path.write_text(TRACKLETS)
    (track,) = read_tracklets(path)
    assert track.label == "Car" and track.box_at(2) is None and track.box_at(5) is None
    box = track.box_at(4)
    assert np.allclose(box, [11, 2, -1.7, 4.0, 1.6, 1.5, 0.5])
    corners = tracklet_corners(box)[0]
    assert np.allclose(corners[:, :2].mean(0), [11, 2]) and np.allclose(corners[4:, 2], -1.7)
    assert np.allclose(corners[:4, 2], -0.2)
    front = corners[[0, 3, 4, 7]].mean(0)[:2] - [11, 2]
    assert np.allclose(front / np.linalg.norm(front), [np.cos(0.5), np.sin(0.5)])


def test_oxts_poses_follow_a_straight_eastward_drive():
    rows = np.zeros((3, 30))
    rows[:, 0] = 49.0
    rows[:, 1] = 8.4 + np.array([0.0, 1e-4, 2e-4])
    poses = oxts_poses(rows)
    assert np.allclose(poses[0], np.eye(4))
    step = poses[1, :3, 3]
    assert step[0] > 7 and abs(step[1]) < 1e-6 and np.allclose(poses[2, :3, 3], 2 * step, atol=1e-6)
