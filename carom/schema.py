"""Column layout and enum tables for the CAROM Air dataset.

Everything here is transcribed from "CAROM Air Dataset Documentation" (Duo Lu, beta),
Section 4 (Tables 3.1 / 3.2 and their notes). If the dataset format changes, this is
the only file that should need editing.
"""

FPS = 29.97  # drone video frame rate (doc, Section 5 note 3)

# ---------------------------------------------------------------------------
# scene_track_data.csv  (Table 3.1) -- one row per (frame, vehicle)
# ---------------------------------------------------------------------------
class D:
    FRAME = 0            # export_image_ID
    DETECTOR = 1         # detector_type
    ESTIMATOR = 2        # estimator_type
    VID = 3              # vehicle_ID (local to a track)
    VTYPE = 4            # vehicle_type
    PREDICTION = 5       # >0 => not observed this frame, state is predicted
    HEADING_FLAG = 6
    MOTION_FLAG = 7
    SHAPE_UC = 8
    HEADING = slice(9, 12)
    LEFT = slice(12, 15)
    DIM = slice(15, 18)          # length, width, height (m)
    DIM_UC = slice(18, 21)
    POS = slice(21, 24)          # x, y, z (m), center of vehicle bottom
    POS_COV = slice(24, 33)      # 3x3 covariance, row-major
    VEL = slice(33, 36)          # vx, vy, vz (m/s)
    VEL_COV = slice(36, 45)
    NCOLS = 45
    INT_COLS = 8                 # columns 0..7 are ints stored as floats


# ---------------------------------------------------------------------------
# scene_track_index.csv  (Table 3.2) -- one row per frame
# ---------------------------------------------------------------------------
class I:
    FRAME = 0            # export_image_ID
    ROW_OFFSET = 1       # first row of this frame in the data file
    NR_VEHICLES = 2
    ORIG_FILE = 3        # original_file_ID
    ORIG_IMAGE = 4       # original_image_ID
    K = slice(5, 14)     # camera intrinsics, row-major 3x3
    R = slice(14, 23)    # camera rotation (XYZ -> camera), row-major 3x3
    T = slice(23, 26)    # camera translation
    NCOLS = 26
    MIN_COLS = 3         # the doc's simplified example only has the first few


DETECTOR_TYPE = {
    0: "mask detector only",
    1: "keypoints, model fit failed",
    2: "keypoints + model fit",
}

ESTIMATOR_TYPE = {
    0: "point-mass KF (x, y, vx, vy)",
    1: "kinematic bicycle EKF",
}

VEHICLE_TYPE = {
    0: "Generic vehicle",
    1: "SUV / van",
    2: "Pickup truck",
    3: "Sedan / coupe",
    4: "Truck / mini truck",
    5: "Semi-truck tractor",
    6: "Semi-truck cargo",
    7: "Bicycle / motorcycle",
    8: "Bus / RV",
    9: "Trailer",
}

# Ten vehicle types are too many to tell apart by color, so the map colors three
# groups; the exact type is shown in the inspector panel.
VEHICLE_GROUP = {0: "Car", 1: "Car", 2: "Car", 3: "Car",
                 4: "Truck / bus", 5: "Truck / bus", 6: "Truck / bus",
                 8: "Truck / bus", 9: "Truck / bus",
                 7: "Two-wheeler"}
GROUP_ORDER = ["Car", "Truck / bus", "Two-wheeler"]

HEADING_FLAG = {
    0: "not estimated (propagated)",
    1: "longer edge of oriented box",
    2: "single keypoint (#32)",
    3: "propagated (reliable)",
    4: "motion only",
    5: "motion + momentum",
    6: "left from keypoints",
    7: "heading from keypoints",
    8: "heading + left from keypoints",
    9: "model fitting (less accurate)",
    10: "model fitting",
}

MOTION_FLAG = {
    0: "not estimated",
    1: "very small, unreliable",
    2: "box centers",
    3: "(unused)",
    4: "sparse optical flow, significant",
    5: "dense pixel comparison, small",
    6: "dense pixel comparison, significant",
    7: "keypoints, small",
    8: "keypoints, significant",
}
