import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
from datetime import datetime
import time

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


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
    # nới lỏng ratio cho ORB,  do Hamming distance rời rạc, 
    # ratio 0.75 sẽ loại bỏ hầu hết các match đúng.
    actual_ratio = 0.85 if method == 'orb' else ratio
    
    for match in raw_matches:
        if len(match) == 2:
            m, n = match
            if m.distance < actual_ratio * n.distance:
                good_matches.append(m)
                
    return good_matches


# def homography_stitching(kp1, kp2, matches, thresh):
#     pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
#     pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
#     if len(matches) > 4:
#         H, status = cv2.findHomography(pts1, pts2, cv2.RANSAC, thresh)
#         return matches, H, status
#     return None

def homography_stitching(kp1, kp2, matches, thresh):
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    
    if len(matches) > 4:
        H, status = cv2.findHomography(pts1, pts2, cv2.RANSAC, thresh)
        
        if H is not None:
            return matches, H, status
            
    return None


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
 
    x = x + padding
    y = y + padding
    x2 = min(x + rw - 2 * padding, w)
    y2 = min(y + rh - 2 * padding, h)
 
    cropped = img[y:y2, x:x2]
    return cropped


def calculate_sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var


def calculate_psnr(img1, img2):
    h = min(img1.shape[0], img2.shape[0])
    w = min(img1.shape[1], img2.shape[1])
    img1_resized = cv2.resize(img1, (w, h))
    img2_resized = cv2.resize(img2, (w, h))
    
    mse = np.mean((img1_resized.astype(float) - img2_resized.astype(float)) ** 2)
    if mse == 0:
        return 100
    PIXEL_MAX = 255.0
    psnr = 20 * np.log10(PIXEL_MAX / np.sqrt(mse))
    return psnr


def calculate_ssim_manual(img1, img2, window_size=11):
    h = min(img1.shape[0], img2.shape[0])
    w = min(img1.shape[1], img2.shape[1])
    img1_resized = cv2.resize(img1, (w, h))
    img2_resized = cv2.resize(img2, (w, h))
    gray1 = cv2.cvtColor(img1_resized, cv2.COLOR_BGR2GRAY).astype(float)
    gray2 = cv2.cvtColor(img2_resized, cv2.COLOR_BGR2GRAY).astype(float)
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(gray1, (window_size, window_size), 1.5)
    mu2 = cv2.GaussianBlur(gray2, (window_size, window_size), 1.5)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(gray1 ** 2, (window_size, window_size), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(gray2 ** 2, (window_size, window_size), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(gray1 * gray2, (window_size, window_size), 1.5) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def evaluate_feature_detection(images, method):
    """
    Đánh giá feature detection cho từng method
    """
    detector = create_detector(method)
    metrics = {
        'num_keypoints_per_image': [],
        'avg_keypoints': 0,
        'total_keypoints': 0
    }
    
    for i, img in enumerate(images):
        kp, des = detect_and_compute(detector, img)
        num_kp = len(kp) if kp is not None else 0
        metrics['num_keypoints_per_image'].append(num_kp)
        metrics['total_keypoints'] += num_kp
    
    metrics['avg_keypoints'] = metrics['total_keypoints'] / len(images)
    return metrics


def evaluate_matching(images, method, ratio=0.75):
    detector = create_detector(method)
    n = len(images)
    
    metrics = {
        'matches_per_pair': [],
        'match_ratio_per_pair': [],
        'avg_matches': 0,
        'total_matches': 0
    }
    
    for i in range(n - 1):
        kp1, des1 = detect_and_compute(detector, images[i])
        kp2, des2 = detect_and_compute(detector, images[i + 1])
        
        if des1 is None or des2 is None:
            metrics['matches_per_pair'].append(0)
            metrics['match_ratio_per_pair'].append(0)
            continue
        
        matches = key_points_matching_kNN(des1, des2, ratio, method)
        num_matches = len(matches)
        
        min_kp = min(len(kp1), len(kp2))
        match_ratio = num_matches / min_kp if min_kp > 0 else 0
        
        metrics['matches_per_pair'].append(num_matches)
        metrics['match_ratio_per_pair'].append(match_ratio)
        metrics['total_matches'] += num_matches
    
    if len(metrics['matches_per_pair']) > 0:
        metrics['avg_matches'] = metrics['total_matches'] / len(metrics['matches_per_pair'])
    
    return metrics


def evaluate_ransac(images, method, ratio=0.75, ransac_thresh=3.0):
    detector = create_detector(method)
    n = len(images)
    
    metrics = {
        'inliers_per_pair': [],
        'inlier_ratio_per_pair': [],
        'avg_inliers': 0,
        'total_inliers': 0
    }
    
    for i in range(n - 1):
        kp1, des1 = detect_and_compute(detector, images[i])
        kp2, des2 = detect_and_compute(detector, images[i + 1])
        
        if des1 is None or des2 is None:
            metrics['inliers_per_pair'].append(0)
            metrics['inlier_ratio_per_pair'].append(0)
            continue
        
        matches = key_points_matching_kNN(des1, des2, ratio, method)
        
        if len(matches) < 10:
            metrics['inliers_per_pair'].append(0)
            metrics['inlier_ratio_per_pair'].append(0)
            continue
        
        result = homography_stitching(kp1, kp2, matches, ransac_thresh)
        if result is None:
            metrics['inliers_per_pair'].append(0)
            metrics['inlier_ratio_per_pair'].append(0)
            continue
        
        _, H, status = result
        num_inliers = np.sum(status)
        inlier_ratio = num_inliers / len(matches) if len(matches) > 0 else 0
        
        metrics['inliers_per_pair'].append(num_inliers)
        metrics['inlier_ratio_per_pair'].append(inlier_ratio)
        metrics['total_inliers'] += num_inliers
    
    if len(metrics['inliers_per_pair']) > 0:
        metrics['avg_inliers'] = metrics['total_inliers'] / len(metrics['inliers_per_pair'])
    
    return metrics


def run_stitching_pipeline(images, method='sift', ratio=0.75, ransac_thresh=3.0):
    n = len(images)
    detector = create_detector(method)
    h_matrices = []

    for i in range(n - 1):
        kp1, des1 = detect_and_compute(detector, images[i])
        kp2, des2 = detect_and_compute(detector, images[i + 1])

        if des1 is None or des2 is None:
            return None

        matches = key_points_matching_kNN(des1, des2, ratio, method)

        if len(matches) < 10:
            return None

        result = homography_stitching(kp1, kp2, matches, ransac_thresh)
        if result is None:
            return None
            
        _, H, _ = result
        h_matrices.append(H)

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
    
    for i in range(n):
        h, w = images[i].shape[:2]
        M = T @ H_to_center[i]

        mask = np.ones((h, w), dtype=np.uint8) * 255
        mask_warped = cv2.warpPerspective(mask, M, (cw, ch))
        dist = cv2.distanceTransform(mask_warped, cv2.DIST_L2, 5)
        dist = (dist / dist.max()) ** 50.0  
        dist = dist[..., np.newaxis]
        
        img_warped = cv2.warpPerspective(images[i], M, (cw, ch))
        
        acc_img += img_warped.astype(np.float32) * dist
        acc_weight += dist

    acc_weight[acc_weight == 0] = 1e-6
    result = (acc_img / acc_weight).astype(np.uint8)
    result = crop_black_borders(result)

    return result


def comprehensive_evaluation(folder, methods=['sift', 'orb'], scale=0.4, focal_length=1.2):
    print(f"\n{'='*80}")
    print(f"ĐÁNH GIÁ ĐỊNH LƯỢNG - IMAGE STITCHING")
    print(f"{'='*80}\n")
    
    print(f"[1/6] Đang load ảnh từ folder '{folder}'...")
    images_original = load_images(folder, scale=scale)
    if len(images_original) == 0:
        print(f"ERROR: Không tìm thấy ảnh trong folder '{folder}'")
        return None
    print(f"      Đã load {len(images_original)} ảnh")

    print(f"\n[2/6] Đang áp dụng cylindrical warping...")
    images = [cylindrical_warp(im, focal_length) for im in images_original]
    print(f"      Hoàn thành warping")
    
    results = {}
    
    for method in methods:
        print(f"\n[3/6] Đang đánh giá method: {method.upper()}")
        print(f"      {'-'*60}")
        
        start_time = time.time()
        
        print(f"      Đánh giá feature detection...")
        feature_metrics = evaluate_feature_detection(images, method)
        
        print(f"      Đánh giá feature matching...")
        matching_metrics = evaluate_matching(images, method)
        
        print(f"      Đánh giá RANSAC inliers...")
        ransac_metrics = evaluate_ransac(images, method)
        
        print(f"      Đang ghép ảnh...")
        output = run_stitching_pipeline(images, method=method, ratio=0.75, ransac_thresh=3.0)
        
        elapsed_time = time.time() - start_time
        
        if output is not None:
            print(f"      Đánh giá chất lượng output...")
            sharpness = calculate_sharpness(output)
            
            output_path = f"output_{method}_evaluation.jpg"
            cv2.imwrite(output_path, output)
            
            results[method] = {
                'feature_detection': feature_metrics,
                'matching': matching_metrics,
                'ransac': ransac_metrics,
                'output_quality': {
                    'sharpness': sharpness,
                    'resolution': f"{output.shape[1]}x{output.shape[0]}",
                    'width': output.shape[1],
                    'height': output.shape[0],
                    'total_pixels': output.shape[0] * output.shape[1]
                },
                'performance': {
                    'processing_time': elapsed_time
                },
                'success': True
            }
            print(f"      Hoàn thành đánh giá {method.upper()} ({elapsed_time:.2f}s)")
        else:
            print(f"      Ghép ảnh thất bại với method {method.upper()}")
            results[method] = {'success': False}
    
    print(f"\n[4/6] Tính toán metrics so sánh giữa các method...")
    
    if all(results[m]['success'] for m in methods):
        print(f"      Tính PSNR và SSIM...")
        output_sift = cv2.imread(f"output_sift_evaluation.jpg")
        output_orb = cv2.imread(f"output_orb_evaluation.jpg")
        
        if output_sift is not None and output_orb is not None:
            psnr = calculate_psnr(output_sift, output_orb)
            ssim = calculate_ssim_manual(output_sift, output_orb)
            
            results['comparison'] = {
                'psnr_between_methods': psnr,
                'ssim_between_methods': ssim
            }
            print(f"      Hoàn thành tính toán")
    
    print(f"\n[5/6] Đang tạo visualization và báo cáo...")
    create_visualizations(results, methods)
    print(f"      Đã tạo các biểu đồ")
    
    print(f"\n[6/6] Đang lưu kết quả...")
    save_results_to_json(results, folder)
    print(f"      Đã lưu kết quả vào file JSON")
    print_summary_table(results, methods)
    
    return results


def create_visualizations(results, methods):
    plt.style.use('seaborn-v0_8-darkgrid')
    fig = plt.figure(figsize=(20, 12))

    ax1 = plt.subplot(2, 3, 1)
    for method in methods:
        if results[method]['success']:
            data = results[method]['feature_detection']['num_keypoints_per_image']
            x = range(len(data))
            ax1.plot(x, data, marker='o', linewidth=2, markersize=8, label=method.upper())
    ax1.set_xlabel('Image Index', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Number of Keypoints', fontsize=12, fontweight='bold')
    ax1.set_title('Feature Detection: Keypoints per Image', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    ax2 = plt.subplot(2, 3, 2)
    for method in methods:
        if results[method]['success']:
            data = results[method]['matching']['matches_per_pair']
            x = range(len(data))
            ax2.plot(x, data, marker='s', linewidth=2, markersize=8, label=method.upper())
    ax2.set_xlabel('Image Pair Index', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Number of Matches', fontsize=12, fontweight='bold')
    ax2.set_title('Feature Matching: Matches per Pair', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    ax3 = plt.subplot(2, 3, 3)
    for method in methods:
        if results[method]['success']:
            data = results[method]['ransac']['inlier_ratio_per_pair']
            x = range(len(data))
            ax3.plot(x, data, marker='^', linewidth=2, markersize=8, label=method.upper())
    ax3.set_xlabel('Image Pair Index', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Inlier Ratio', fontsize=12, fontweight='bold')
    ax3.set_title('RANSAC: Inlier Ratio per Pair', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0, 1.05])
    
    ax4 = plt.subplot(2, 3, 4)
    metrics_names = ['Avg Keypoints', 'Avg Matches', 'Avg Inliers']
    x_pos = np.arange(len(metrics_names))
    width = 0.35
    
    for i, method in enumerate(methods):
        if results[method]['success']:
            values = [
                results[method]['feature_detection']['avg_keypoints'],
                results[method]['matching']['avg_matches'],
                results[method]['ransac']['avg_inliers']
            ]
            ax4.bar(x_pos + i*width, values, width, label=method.upper(), alpha=0.8)
    
    ax4.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Value', fontsize=12, fontweight='bold')
    ax4.set_title('Average Metrics Comparison', fontsize=14, fontweight='bold')
    ax4.set_xticks(x_pos + width/2)
    ax4.set_xticklabels(metrics_names)
    ax4.legend(fontsize=11)
    ax4.grid(True, alpha=0.3, axis='y')
    
    ax5 = plt.subplot(2, 3, 5)
    time_data = []
    time_labels = []
    colors = ['#3498db', '#e74c3c']
    
    for i, method in enumerate(methods):
        if results[method]['success']:
            time_data.append(results[method]['performance']['processing_time'])
            time_labels.append(method.upper())
    
    bars = ax5.bar(time_labels, time_data, color=colors[:len(time_labels)], alpha=0.8, edgecolor='black', linewidth=1.5)
    ax5.set_ylabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax5.set_title('Processing Time Comparison', fontsize=14, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='y')
    
    for bar in bars:
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}s',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax6 = plt.subplot(2, 3, 6)
    quality_metrics = ['Sharpness', 'Resolution (MPs)']
    x_pos = np.arange(len(quality_metrics))
    width = 0.35
    
    for i, method in enumerate(methods):
        if results[method]['success']:
            sharpness = results[method]['output_quality']['sharpness']
            resolution_mp = results[method]['output_quality']['total_pixels'] / 1_000_000
            values = [sharpness / 100, resolution_mp]  # Scale sharpness
            ax6.bar(x_pos + i*width, values, width, label=method.upper(), alpha=0.8)
    
    ax6.set_xlabel('Quality Metrics', fontsize=12, fontweight='bold')
    ax6.set_ylabel('Value (normalized)', fontsize=12, fontweight='bold')
    ax6.set_title('Output Quality Comparison', fontsize=14, fontweight='bold')
    ax6.set_xticks(x_pos + width/2)
    ax6.set_xticklabels(quality_metrics)
    ax6.legend(fontsize=11)
    ax6.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('quantitative_evaluation_charts.png', dpi=300, bbox_inches='tight')


def save_results_to_json(results, folder):
    output_data = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'dataset': folder,
        'results': results
    }
    
    with open('evaluation_results.json', 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False, cls=NumpyEncoder)


def print_summary_table(results, methods):
    print(f"{'Metric':<40} {'SIFT':>15} {'ORB':>15}")
    print(f"{'-'*80}")
    
    print(f"\n{'FEATURE DETECTION':^80}")
    print(f"{'-'*80}")
    for method in methods:
        if results[method]['success']:
            avg_kp = results[method]['feature_detection']['avg_keypoints']
            print(f"{'Average Keypoints per Image':<40} {avg_kp:>15.1f}", end='')
            if method == methods[-1]:
                print()
    
    print(f"\n{'FEATURE MATCHING':^80}")
    print(f"{'-'*80}")
    for method in methods:
        if results[method]['success']:
            avg_match = results[method]['matching']['avg_matches']
            print(f"{'Average Matches per Pair':<40} {avg_match:>15.1f}", end='')
            if method == methods[-1]:
                print()
    
    print(f"\n{'RANSAC':^80}")
    print(f"{'-'*80}")
    for method in methods:
        if results[method]['success']:
            avg_inliers = results[method]['ransac']['avg_inliers']
            print(f"{'Average Inliers per Pair':<40} {avg_inliers:>15.1f}", end='')
            if method == methods[-1]:
                print()
    
    print(f"\n{'OUTPUT QUALITY':^80}")
    print(f"{'-'*80}")
    for method in methods:
        if results[method]['success']:
            sharpness = results[method]['output_quality']['sharpness']
            resolution = results[method]['output_quality']['resolution']
            print(f"{'Sharpness (Laplacian Variance)':<40} {sharpness:>15.1f}", end='')
            if method == methods[-1]:
                print()
    
    for method in methods:
        if results[method]['success']:
            resolution = results[method]['output_quality']['resolution']
            print(f"{'Output Resolution':<40} {resolution:>15}", end='')
            if method == methods[-1]:
                print()
    
    print(f"\n{'PERFORMANCE':^80}")
    print(f"{'-'*80}")
    for method in methods:
        if results[method]['success']:
            time_taken = results[method]['performance']['processing_time']
            print(f"{'Processing Time (seconds)':<40} {time_taken:>15.2f}", end='')
            if method == methods[-1]:
                print()
    
    if 'comparison' in results:
        print(f"\n{'COMPARISON BETWEEN METHODS':^80}")
        print(f"{'-'*80}")
        print(f"{'PSNR (SIFT vs ORB)':<40} {results['comparison']['psnr_between_methods']:>15.2f} dB")
        print(f"{'SSIM (SIFT vs ORB)':<40} {results['comparison']['ssim_between_methods']:>15.4f}")
    
    print(f"\n{'='*80}\n")


if __name__ == '__main__':
    FOLDER = "img"  
    SCALE = 0.4
    FOCAL_LENGTH = 1.2
    METHODS = ['sift', 'orb']
    
    results = comprehensive_evaluation(
        folder=FOLDER,
        methods=METHODS,
        scale=SCALE,
        focal_length=FOCAL_LENGTH
    )