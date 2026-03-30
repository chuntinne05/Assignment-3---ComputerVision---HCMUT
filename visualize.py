import os
import cv2
import numpy as np


def load_images(folder, scale=0.4):
    images = []
    paths = sorted(os.listdir(folder), reverse=True)
    for img_path in paths:
        full_path = os.path.join(folder, img_path)
        img = cv2.imread(full_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        images.append(img)
    print(f"[INFO] Đã load {len(images)} ảnh.")
    return images


def cylindrical_warp(img, f):
    h, w = img.shape[:2]
    f = w * f 

    y_i, x_i = np.indices((h, w))
    x_c = x_i - w / 2.0
    y_c = y_i - h / 2.0

    omega = x_c / f
    x_img = (f * np.tan(omega)) + w / 2.0
    y_img = (y_c / np.cos(omega)) + h / 2.0

    map_x = np.float32(x_img)
    map_y = np.float32(y_img)

    warped_img = cv2.remap(img, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)

    gray = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
    mask = (gray > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x_r, y_r, w_r, h_r = cv2.boundingRect(c)
        warped_img = warped_img[y_r+2:y_r+h_r-2, x_r+2:x_r+w_r-2]

    return warped_img


def create_detector(method):
    if method == 'sift':
        return cv2.SIFT_create()
    elif method == 'orb':
        return cv2.ORB_create(nfeatures=8000)


def detect_and_compute(detector, img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return detector.detectAndCompute(gray, None)


def create_matching_object(method):
    if method == 'sift':
        return cv2.BFMatcher(cv2.NORM_L2)
    elif method == 'orb':
        return cv2.BFMatcher(cv2.NORM_HAMMING)


def key_points_matching_kNN(des1, des2, ratio, method):
    bf = create_matching_object(method)
    raw_matches = bf.knnMatch(des1, des2, k=2)
    good_matches = []
    for m, n in raw_matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)
    return good_matches


def homography_stitching(kp1, kp2, matches, thresh):
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    if len(matches) > 4:
        H, status = cv2.findHomography(pts1, pts2, cv2.RANSAC, thresh)
        return matches, H, status
    return None

def save_preprocessed_images(images, dir):

    out_dir = os.path.join(dir, "01_preprocessed")
    if not os.path.exists(out_dir): os.makedirs(out_dir)

    for i, img in enumerate(images):
        cv2.imwrite(os.path.join(out_dir, f"warped_img_{i}.jpg"), img)


def visualize_all_keypoints(images, detector, dir):

    out_dir = os.path.join(dir, "02_all_keypoints")
    if not os.path.exists(out_dir): os.makedirs(out_dir)

    for i, img in enumerate(images):
        kp, _ = detect_and_compute(detector, img)
        img_kp = cv2.drawKeypoints(img, kp, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT)
        cv2.imwrite(os.path.join(out_dir, f"kp_img_{i}.jpg"), img_kp)


def visualize_crop_rectangle(img, mask, rect, dir):

    out_dir = os.path.join(dir, "07_crop_visualization")
    if not os.path.exists(out_dir): os.makedirs(out_dir)

    mask_color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    x, y, w, h = rect

    cv2.rectangle(mask_color, (x, y), (x + w, y + h), (0, 255, 0), 10)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask_color, contours, -1, (255, 0, 0), 5) 
    
    cv2.imwrite(os.path.join(out_dir, "largest_rect_crop.jpg"), mask_color)

def run_pipeline(images, method='sift', ratio=0.75, ransac_thresh=4.0, dir="debug_output"):

    if not os.path.exists(dir): os.makedirs(dir)

    n = len(images)
    detector = create_detector(method)
    h_matrices = []

    save_preprocessed_images(images, dir)

    visualize_all_keypoints(images, detector, dir)

    match_out_dir = os.path.join(dir, "03_pairwise_matches")
    inlier_out_dir = os.path.join(dir, "04_ransac_inliers")
    for d in [match_out_dir, inlier_out_dir]:
        if not os.path.exists(d): os.makedirs(d)

    for i in range(n - 1):
        kp1, des1 = detect_and_compute(detector, images[i])
        kp2, des2 = detect_and_compute(detector, images[i + 1])

        if des1 is None or des2 is None:
            print(f"Không có descriptor tại cặp {i}-{i+1}")
            return None

        matches = key_points_matching_kNN(des1, des2, ratio, method)
        print(f"[INFO] Cặp {i}-{i+1}: {len(matches)} matches")

        img_matches = cv2.drawMatches(images[i], kp1, images[i+1], kp2, matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imwrite(os.path.join(match_out_dir, f"matches_{i}_{i+1}.jpg"), img_matches)

        if len(matches) < 10:
            print(f"Không đủ matches tại cặp {i}-{i+1}")
            return None

        result = homography_stitching(kp1, kp2, matches, ransac_thresh)
        if result is None: return None
        _, H, status = result
        h_matrices.append(H)

        inliers = [m for idx, m in enumerate(matches) if status[idx][0] == 1]
        img_inliers = cv2.drawMatches(images[i], kp1, images[i+1], kp2, inliers, None, matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imwrite(os.path.join(inlier_out_dir, f"inliers_{i}_{i+1}.jpg"), img_inliers)

    center_idx = n // 2
    H_to_center = [np.eye(3) for _ in range(n)]

    for i in range(center_idx - 1, -1, -1):
        H_to_center[i] = H_to_center[i + 1] @ h_matrices[i]

    for i in range(center_idx + 1, n):
        H_to_center[i] = np.linalg.inv(h_matrices[i - 1]) @ H_to_center[i - 1]

    all_corners = []
    for i in range(n):
        h, w = images[i].shape[:2]
        corners = np.float32([[0,0], [w,0], [w,h], [0,h]]).reshape(-1,1,2)
        warped = cv2.perspectiveTransform(corners, H_to_center[i])
        all_corners.append(warped)
        
    all_corners = np.concatenate(all_corners, axis=0)
    x_min, y_min = np.int32(all_corners.min(axis=0).ravel())
    x_max, y_max = np.int32(all_corners.max(axis=0).ravel())

    T = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
    cw, ch = x_max - x_min, y_max - y_min
    
    acc_img = np.zeros((ch, cw, 3), dtype=np.float32)
    acc_weight = np.zeros((ch, cw, 1), dtype=np.float32)

    proj_out_dir = os.path.join(dir, "05_projected_images")
    if not os.path.exists(proj_out_dir): os.makedirs(proj_out_dir)

    for i in range(n):
        h, w = images[i].shape[:2]
        M = T @ H_to_center[i]

        mask = np.ones((h, w), dtype=np.uint8) * 255
        mask_warped = cv2.warpPerspective(mask, M, (cw, ch))
        
        img_warped = cv2.warpPerspective(images[i], M, (cw, ch))
        cv2.imwrite(os.path.join(proj_out_dir, f"projected_img_{i}.jpg"), img_warped)
        
        dist = cv2.distanceTransform(mask_warped, cv2.DIST_L2, 5)
        dist = (dist / dist.max()) ** 50.0  
        dist = dist[..., np.newaxis]
        
        acc_img += img_warped.astype(np.float32) * dist
        acc_weight += dist

    blend_out_dir = os.path.join(dir, "06_blending_weights")
    if not os.path.exists(blend_out_dir): os.makedirs(blend_out_dir)

    weight_map_viz = (acc_weight / acc_weight.max() * 255).astype(np.uint8)

    weight_map_colored = cv2.applyColorMap(weight_map_viz, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(blend_out_dir, "blend_weight_map.jpg"), weight_map_colored)

    acc_weight[acc_weight == 0] = 1e-6
    result = (acc_img / acc_weight).astype(np.uint8)

    cv2.imwrite(f'output_{method}_raw.jpg', result)

    result_gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(result_gray, 10, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    rect = find_largest_rectangle(mask)
    visualize_crop_rectangle(result, mask, rect, dir)

    result_cropped = crop_black_borders(result)

    return result_cropped


def find_largest_rectangle(mask: np.ndarray):
    rows, cols = mask.shape
    heights = np.zeros(cols, dtype=np.int32)
    best = (0, 0, 0, 0)
    best_area = 0
 
    for row in range(rows):
        for col in range(cols):
            if mask[row, col] > 0:
                heights[col] += 1
            else:
                heights[col] = 0
 
        stack = []
        for i in range(cols + 1):
            h = heights[i] if i < cols else 0
            while stack and heights[stack[-1]] > h:
                height = heights[stack.pop()]
                width = i if not stack else i - stack[-1] - 1
                x = 0 if not stack else stack[-1] + 1
                area = height * width
                if area > best_area:
                    best_area = area
                    best = (x, row - height + 1, width, height)
            stack.append(i)
 
    return best
 
 
def crop_black_borders(img, threshold=10, padding=2):
    h, w = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
 
    x, y, rw, rh = find_largest_rectangle(mask)
 
    x  = x  + padding
    y  = y  + padding
    x2 = min(x + rw - 2 * padding, w)
    y2 = min(y + rh - 2 * padding, h)
 
    cropped = img[y:y2, x:x2]
    return cropped


if __name__ == '__main__':
    FOLDER = "BK-H6-imgs"
    SCALE = 0.4
    FOCAL_LENGTH = 1.2   
    METHOD = 'orb'

    dir = "visualize_orb"
    if not os.path.exists(dir): os.makedirs(dir)

    imgs = load_images(FOLDER, scale=SCALE)

    if len(imgs) > 0:
        imgs_warped = [cylindrical_warp(im, FOCAL_LENGTH) for im in imgs]

        output = run_pipeline(imgs_warped, method=METHOD, ratio=0.75, ransac_thresh=3.0, dir=dir)

        if output is not None:
            cv2.imwrite(f"output_{METHOD}.jpg", output)
