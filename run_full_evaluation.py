import os
import subprocess
import sys
import shutil
from datetime import datetime


def print_header(text):
    print(f"\n{'='*80}")
    print(f"{text:^80}")
    print(f"{'='*80}\n")


def print_step(step_num, total_steps, text):
    print(f"\n[Step {step_num}/{total_steps}] {text}")
    print(f"{'-'*80}")


def run_qualitative_evaluation(folder, method, scale=0.4, focal_length=1.2):
    import cv2
    import numpy as np
    
    from quantitative_evaluation import (
        load_images, cylindrical_warp, create_detector, detect_and_compute,
        key_points_matching_kNN, homography_stitching, find_largest_rectangle,
        crop_black_borders
    )
    
    print(f"   Method: {method.upper()}")
    print(f"   Đang load ảnh từ '{folder}'...")
    
    images = load_images(folder, scale=scale)
    if len(images) == 0:
        print(f"   Không tìm thấy ảnh trong folder '{folder}'")
        return False
    
    print(f"   Đã load {len(images)} ảnh")
    
    images_warped = [cylindrical_warp(im, focal_length) for im in images]
    
    dir_name = f"debug_output_{method}"
    if os.path.exists(dir_name):
        shutil.rmtree(dir_name)
    os.makedirs(dir_name)
    
    n = len(images_warped)
    detector = create_detector(method)
    h_matrices = []
    
    out_dir = os.path.join(dir_name, "01_preprocessed")
    os.makedirs(out_dir, exist_ok=True)
    for i, img in enumerate(images_warped):
        cv2.imwrite(os.path.join(out_dir, f"warped_img_{i}.jpg"), img)
    
    out_dir = os.path.join(dir_name, "02_all_keypoints")
    os.makedirs(out_dir, exist_ok=True)
    for i, img in enumerate(images_warped):
        kp, _ = detect_and_compute(detector, img)
        img_kp = cv2.drawKeypoints(img, kp, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT)
        cv2.imwrite(os.path.join(out_dir, f"kp_img_{i}.jpg"), img_kp)
    
    match_out_dir = os.path.join(dir_name, "03_pairwise_matches")
    inlier_out_dir = os.path.join(dir_name, "04_ransac_inliers")
    os.makedirs(match_out_dir, exist_ok=True)
    os.makedirs(inlier_out_dir, exist_ok=True)
    
    ratio = 0.75
    ransac_thresh = 3.0
    
    for i in range(n - 1):
        kp1, des1 = detect_and_compute(detector, images_warped[i])
        kp2, des2 = detect_and_compute(detector, images_warped[i + 1])
        
        if des1 is None or des2 is None:
            continue
        
        matches = key_points_matching_kNN(des1, des2, ratio, method)
        
        img_matches = cv2.drawMatches(images_warped[i], kp1, images_warped[i+1], kp2, 
                                     matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imwrite(os.path.join(match_out_dir, f"matches_{i}_{i+1}.jpg"), img_matches)
        
        if len(matches) < 10:
            continue
        
        result = homography_stitching(kp1, kp2, matches, ransac_thresh)
        if result is None:
            continue
            
        _, H, status = result
        h_matrices.append(H)
        
        inliers = [m for idx, m in enumerate(matches) if status[idx][0] == 1]
        img_inliers = cv2.drawMatches(images_warped[i], kp1, images_warped[i+1], kp2, 
                                     inliers, None, matchColor=(0, 255, 0), 
                                     flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imwrite(os.path.join(inlier_out_dir, f"inliers_{i}_{i+1}.jpg"), img_inliers)
    
    if len(h_matrices) < n - 1:
        print(f"   Pipeline fail")
        return False
    
    center_idx = n // 2
    H_to_center = [np.eye(3) for _ in range(n)]
    
    for i in range(center_idx - 1, -1, -1):
        H_to_center[i] = H_to_center[i + 1] @ h_matrices[i]
    
    for i in range(center_idx + 1, n):
        H_to_center[i] = np.linalg.inv(h_matrices[i - 1]) @ H_to_center[i - 1]
    
    all_corners = []
    for i in range(n):
        h, w = images_warped[i].shape[:2]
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
    
    proj_out_dir = os.path.join(dir_name, "05_projected_images")
    os.makedirs(proj_out_dir, exist_ok=True)
    
    for i in range(n):
        h, w = images_warped[i].shape[:2]
        M = T @ H_to_center[i]
        
        mask = np.ones((h, w), dtype=np.uint8) * 255
        mask_warped = cv2.warpPerspective(mask, M, (cw, ch))
        
        img_warped = cv2.warpPerspective(images_warped[i], M, (cw, ch))
        cv2.imwrite(os.path.join(proj_out_dir, f"projected_img_{i}.jpg"), img_warped)
        
        dist = cv2.distanceTransform(mask_warped, cv2.DIST_L2, 5)
        dist = (dist / dist.max()) ** 50.0
        dist = dist[..., np.newaxis]
        
        acc_img += img_warped.astype(np.float32) * dist
        acc_weight += dist
    
    blend_out_dir = os.path.join(dir_name, "06_blending_weights")
    os.makedirs(blend_out_dir, exist_ok=True)
    
    weight_map_viz = (acc_weight / acc_weight.max() * 255).astype(np.uint8)
    weight_map_colored = cv2.applyColorMap(weight_map_viz, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(blend_out_dir, "blend_weight_map.jpg"), weight_map_colored)

    acc_weight[acc_weight == 0] = 1e-6
    result = (acc_img / acc_weight).astype(np.uint8)
    
    cv2.imwrite(os.path.join(dir_name, f"output_{method}_raw.jpg"), result)
    
    result_gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(result_gray, 10, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    rect = find_largest_rectangle(mask)
    
    out_dir = os.path.join(dir_name, "07_crop_visualization")
    os.makedirs(out_dir, exist_ok=True)
    
    mask_color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    x, y, w, h = rect
    cv2.rectangle(mask_color, (x, y), (x + w, y + h), (0, 255, 0), 10)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask_color, contours, -1, (255, 0, 0), 5)
    cv2.imwrite(os.path.join(out_dir, "largest_rect_crop.jpg"), mask_color)
    
    result_cropped = crop_black_borders(result)
    cv2.imwrite(os.path.join(dir_name, f"output_{method}_final.jpg"), result_cropped)
    
    return True


def main():
    print(f"Thời gian bắt đầu: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    FOLDER = "img" 
    SCALE = 0.4
    FOCAL_LENGTH = 1.2
    METHODS = ['sift', 'orb']
    
    print(f"\nCấu hình:")
    print(f"  Folder ảnh: {FOLDER}")
    print(f"  Scale: {SCALE}")
    print(f"  Focal length: {FOCAL_LENGTH}")
    print(f"  Methods: {', '.join([m.upper() for m in METHODS])}")
    
    if not os.path.exists(FOLDER):
        print(f"\n ERROR: Folder '{FOLDER}' không tồn tại!")
        print(f"   Vui lòng:")
        print(f"   1. Tạo folder '{FOLDER}'")
        print(f"   2. Copy ảnh vào folder")
        print(f"   3. Hoặc sửa biến FOLDER trong script này")
        return
    
    for i, method in enumerate(METHODS, 1):
        print_step(i, len(METHODS) * 2, f"Đánh giá định tính - {method.upper()}")
        success = run_qualitative_evaluation(FOLDER, method, SCALE, FOCAL_LENGTH)
        if not success:
            print(f"{method.upper()} lỗi")
    
    
    try:
        from quantitative_evaluation import comprehensive_evaluation
        
        results = comprehensive_evaluation(
            folder=FOLDER,
            methods=METHODS,
            scale=SCALE,
            focal_length=FOCAL_LENGTH
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()