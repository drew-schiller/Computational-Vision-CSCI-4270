import sys, cv2, os
import numpy as np
from matplotlib import pyplot as plt

def get_images(img_dir):
    start_cwd = os.getcwd()
    os.chdir(img_dir)
    img_name_list = os.listdir('./')
    img_name_list = [name for name in img_name_list if 'jpg' in name.lower()]
    img_name_list.sort()

    img_list = []
    img_list_color = []
    for i_name in img_name_list:
        im = cv2.imread(i_name, cv2.IMREAD_GRAYSCALE)
        im_color = cv2.cvtColor(cv2.imread(i_name, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGBA)
        if im is None or im_color is None:
            print('Could not open', i_name)
            sys.exit(0)
        img_list.append(im)
        img_list_color.append(im_color)

    os.chdir(start_cwd)
    return img_name_list, img_list, img_list_color

# Read in images and names
show = True
in_dir = sys.argv[1]
out_dir = sys.argv[2]
image_names, images, images_color = get_images(in_dir)

# SIFT keypoint extraction and descriptor computation
sift_alg = cv2.SIFT_create()
im_kp = [None] * len(images)
im_des = [None] * len(images)
for i in range(len(images)):
    im_kp[i], im_des[i] = sift_alg.detectAndCompute(images[i].astype(np.uint8), None)
    print(len(im_kp[i]), "keypoints detected in", image_names[i])

# Match all image pairs
for i in range(len(images)-1):
    for j in range(i+1, len(images)):

        print("For the pair of images", image_names[i], "and", image_names[j], ":")

        # Find matches and perform ratio test
        bf = cv2.BFMatcher(cv2.NORM_L1, False)
        bf_matches = bf.knnMatch(im_des[i], im_des[j], k=2)
        ratio_matches = []
        matched_kpi = []
        matched_kpj = []
        for x, y in bf_matches:
            if float(x.distance) / y.distance < 0.8:
                ratio_matches.append(x)
                matched_kpi.append(im_kp[i][x.queryIdx])
                matched_kpj.append(im_kp[j][x.trainIdx])
        print("\t{:n} matches detected".format(len(ratio_matches)))
        print("\t{:0.2f}% of keypoints in {:s} are matched".format(len(matched_kpi) / len(im_kp[i]) * 100, image_names[i]))
        print("\t{:0.2f}% of keypoints in {:s} are matched".format(len(matched_kpj) / len(im_kp[j]) * 100, image_names[j]))
        im_match = cv2.drawMatches(images[i], im_kp[i], images[j], im_kp[j], ratio_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        plt.imshow(im_match)
        if show: plt.show()
        im_out = cv2.cvtColor(im_match, cv2.COLOR_BGR2RGB)
        cv2.imwrite(out_dir + "/" + image_names[i][:-4] + "_" + image_names[j][:-4] + "-matches.jpg", im_out)

        # Determine if images can be matched
        if len(ratio_matches) < 25 or len(ratio_matches) / len(im_kp[i]) < 0.01 or len(ratio_matches) / len(im_kp[j]) < 0.01:
            print("\tThese images appear to show different scenes, so matching will halt.")
            continue
        print("\tThese images appear to show the same scene, continuing matching...")

        # Find fundamental matrix and inlier matches
        F, mask = cv2.findFundamentalMat(np.float32(list(map(lambda d: d.pt, matched_kpi))), np.float32(list(map(lambda d: d.pt, matched_kpj))), cv2.FM_RANSAC, 5, 0.99, None)
        inlier_matches = []
        inlier_kpi = []
        inlier_kpj = []
        for x in range(len(ratio_matches)):
            if mask[x] == 1:
                inlier_matches.append(ratio_matches[x])
                inlier_kpi.append(im_kp[i][ratio_matches[x].queryIdx])
                inlier_kpj.append(im_kp[j][ratio_matches[x].trainIdx])
        print("\t{:n} matches are inliers ({:0.2f}%)".format(len(inlier_matches), len(inlier_matches) / len(ratio_matches) * 100))
        im_inliers = cv2.drawMatches(images[i], im_kp[i], images[j], im_kp[j], inlier_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        plt.imshow(im_inliers)
        if show: plt.show()
        im_out = cv2.cvtColor(im_inliers, cv2.COLOR_BGR2RGB)
        cv2.imwrite(out_dir + "/" + image_names[i][:-4] + "_" + image_names[j][:-4] + "-inliers.jpg", im_out)

        # Find epipolar lines
        epipolar_lines = cv2.computeCorrespondEpilines(np.float32(list(map(lambda d: d.pt, inlier_kpi))), 0, F, None)
        im_epipolar = images[j]
        im_epipolar = cv2.cvtColor(im_epipolar, cv2.COLOR_GRAY2BGR)
        for l in epipolar_lines:
            a = l[0][0]
            b = l[0][1]
            c = l[0][2]
            im_epipolar = cv2.line(im_epipolar, (int(-1 * c / a), 0), (0, int(-1 * c / b)), color=list(np.random.random(size=3) * 256))
        plt.imshow(im_epipolar)
        if show: plt.show()

        # Determine if images can be matched again
        if len(inlier_matches) < 10 or len(inlier_matches) / len(ratio_matches) < 0.40:
            print("\tThese images appear to show different scenes, so matching will halt.")
            continue
        print("\tThese images show the same scene, continuing...")

        # Find homography
        H, mask2 = cv2.findHomography(np.float32(list(map(lambda d: d.pt, inlier_kpi))), np.float32(list(map(lambda d: d.pt, inlier_kpj))), cv2.RANSAC, 5, None, confidence=0.99)
        homo_inlier_matches = []
        homo_inlier_kpi = []
        homo_inlier_kpj = []
        for x in range(len(inlier_matches)):
            if mask2[x] == 1:
                homo_inlier_matches.append(inlier_matches[x])
                homo_inlier_kpi.append(im_kp[i][inlier_matches[x].queryIdx])
                homo_inlier_kpj.append(im_kp[j][inlier_matches[x].trainIdx])
        print("\t{:n} matches are homography inliers ({:0.2f}%)".format(len(homo_inlier_matches), len(homo_inlier_matches) / len(ratio_matches) * 100))
        im_homo_inliers = cv2.drawMatches(images[i], im_kp[i], images[j], im_kp[j], homo_inlier_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        plt.imshow(im_homo_inliers)
        if show: plt.show()
        im_out = cv2.cvtColor(im_homo_inliers, cv2.COLOR_BGR2RGB)
        cv2.imwrite(out_dir + "/" + image_names[i][:-4] + "_" + image_names[j][:-4] + "-homography-inliers.jpg", im_out)

        # Determine if images can be aligned
        if len(homo_inlier_matches) / len(inlier_matches) <= 0.30:
            print("\tThese images cannot be accurately aligned, since most inlier matches are not able to be mapped.")
            continue
        print("\tThese images are able to be accurately aligned, since most inlier matches can be mapped.")

        # Merge and blend image pair
        Hinv = np.linalg.inv(H)
        image_blendi = images_color[i]
        image_blendj = images_color[j]
        X = image_blendj.shape[0]*2
        Y = image_blendj.shape[1]*2
        im_merge = np.zeros((X, Y, 4), np.uint8)
        im_merge[0:int(X/2), 0:int(Y/2)] = image_blendi
        im_warp = cv2.warpPerspective(image_blendj, Hinv, (Y, X))
        merge_mask = np.where(im_merge > 0, 1, 0)
        warp_mask = np.where(im_warp > 0, 1, 0)
        blend_mask = merge_mask * warp_mask
        im_warp_blend = np.where(blend_mask > 0, im_warp, 0)
        im_merge_blend = np.where(blend_mask > 0, im_merge, 0)
        im_out = cv2.addWeighted(im_warp_blend, 0.5, im_merge_blend, 0.5, 0)
        im_warp_solid = np.where(blend_mask == 0, im_warp, 0)
        im_merge_solid = np.where(blend_mask == 0, im_merge, 0)
        im_out += im_warp_solid + im_merge_solid     

        plt.imshow(im_out)
        if show: plt.show()
        im_out = cv2.cvtColor(im_out, cv2.COLOR_BGRA2RGB)
        cv2.imwrite(out_dir + "/" + image_names[i][:-4] + "_" + image_names[j][:-4] + ".jpg", im_out)