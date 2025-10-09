import os
# Change to your local directory:
os.chdir(r"C:\Users\nige\OneDrive - Danmarks Tekniske Universitet\Dokumenter\Postdoc\Projects\Detector paper\20250604 beamtimedata\Distortion\For Git")
# Import the distortion functions:
from distortion_functions import *

# --- Input --------------------------------------------------------------------
# Flat/dark-field–corrected checkerboard HDF5 used to compute lens distortion.
# Expect dataset at: 'corrected/image'
fnames = ['grid_scan_3839_corrected.h5'] # Flat and dark field corrected checkerboard pattern,
with h5py.File(fnames[0], 'r') as file:
    image_data = file['corrected/image']
    corrected_data = image_data[:]


# --- Outputs ------------------------------------------------------------------
# This script produces two files:
#   1) 'distortion_coefficients.txt'  - estimated lens distortion parameters
#   2) 'distortion_indices.h5'        - pixel index maps used for correction
# Choose the directory where these outputs will be written.  
output_base = "" # [CONFIG]
save_output = False # [CONFIG]


# Convention:
#   Lines marked with [CONFIG] are the ones you typically change per beamtime.

# Reference:
#   Project overview and scripts (scintillator setup + distortion correction):
#   https://github.com/nigedtu/XtremeCT-Distortion
#   To do: Includes DanMAX helpers for correcting 2D/3D projections (cropped/uncropped).
#   https://github.com/DiamondLightSource/discorpy/tree/master



print("The shape of data is correct." if corrected_data.shape == (10640, 14176) else "Note: The shape of the data does not have the correct shape. Do not crop the projection!")


#%%
# Plot the image and make a zoom in of all four corners and center
#%% Plot checkerboard pattern and zoom-in (with red box + colorbars)
fs = 14
y0, y1 = 3000, 3400   # row indices (start:stop)
x0, x1 = 3000, 3400   # col indices (start:stop)

fig, axs = plt.subplots(1, 2, figsize=(14, 6))

# Left: full image
im_full = axs[0].imshow(corrected_data, cmap='gray', origin='upper')
axs[0].set_title("Original image", fontsize=fs)
axs[0].set_xlabel("X-axis (pixels)", fontsize=fs)
axs[0].set_ylabel("Y-axis (pixels)", fontsize=fs)
# Red rectangle showing the zoomed region
import matplotlib.patches as patches
rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                         fill=False, edgecolor='red', linewidth=1.5)
axs[0].add_patch(rect)
# Colorbar for full image
cbar0 = fig.colorbar(im_full, ax=axs[0])
cbar0.set_label("Intensity", fontsize=fs-2)

# Right: zoomed view (use the same color scaling as the left panel)
zoom = corrected_data[y0:y1, x0:x1]
im_zoom = axs[1].imshow(zoom, cmap='gray', origin='upper', norm=im_full.norm)
axs[1].set_title("Zoom-in Section of Original Image", fontsize=fs)
axs[1].set_xlabel("X-axis (pixels)", fontsize=fs)
axs[1].set_ylabel("Y-axis (pixels)", fontsize=fs)
# Colorbar for zoom
cbar1 = fig.colorbar(im_zoom, ax=axs[1])
cbar1.set_label("Intensity", fontsize=fs-2)

plt.tight_layout()
plt.show()

#%%
# Print stats and data cleanup
#%%
# --- BEFORE: global stats (NaN-safe) ------------------------------------------
mean_val = np.nanmean(corrected_data)
std_val  = np.nanstd(corrected_data)
min_val  = np.nanmin(corrected_data)
max_val  = np.nanmax(corrected_data)
max_count = int(np.sum(corrected_data == max_val))
nan_count = int(np.isnan(corrected_data).sum())
has_nans = nan_count > 0
sat_count = int(np.isclose(corrected_data, 1.0, rtol=0, atol=0).sum())  # exact 1.0

print("\n--- BEFORE (raw corrected_data) ---")
print(f"Mean: {mean_val:.6g}")
print(f"Std:  {std_val:.6g}")
print(f"Min:  {min_val:.6g}")
print(f"Max:  {max_val:.6g}")
print(f"Number of pixels equal to max value ({max_val:.6g}): {max_count:,}")
print(f"Pixels exactly equal to 1.0 (saturated): {sat_count:,}")
print(f"NaNs present: {has_nans} (count: {nan_count:,})")

# --- BEFORE: black/white grouping via Otsu threshold (finite values only) -----
_data = np.asarray(corrected_data, dtype=float)
finite_mask = np.isfinite(_data)
vals = _data[finite_mask]

if vals.size == 0:
    print("Black/White stats (before): no finite data.")
else:
    hist_bins = 256
    hist, bin_edges = np.histogram(vals, bins=hist_bins)
    bin_mids = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    prob = hist.astype(float) / hist.sum()
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * bin_mids)
    mu_t = mu[-1] if mu.size else 0.0
    denom = omega * (1.0 - omega)
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma_b2 = (mu_t * omega - mu) ** 2 / np.where(denom > 0, denom, np.nan)
    sigma_b2[np.isnan(sigma_b2)] = -np.inf
    thr_before = bin_mids[int(np.argmax(sigma_b2))]

    black_vals = vals[vals <  thr_before]
    white_vals = vals[vals >= thr_before]

    b_mean_b = float(np.nanmean(black_vals)) if black_vals.size else float('nan')
    b_std_b  = float(np.nanstd(black_vals))  if black_vals.size else float('nan')
    w_mean_b = float(np.nanmean(white_vals)) if white_vals.size else float('nan')
    w_std_b  = float(np.nanstd(white_vals))  if white_vals.size else float('nan')

    print(f"\nOtsu threshold (before): {thr_before:.6g}")
    print(f"Black squares (before) -> n={black_vals.size:>8}, mean={b_mean_b:.6g}, std={b_std_b:.6g}")
    print(f"White squares (before) -> n={white_vals.size:>8}, mean={w_mean_b:.6g}, std={w_std_b:.6g}")
    print(f"Contrast (white - black, before): {(w_mean_b - b_mean_b):.6g}")

# --- CLEAN: replace NaN, <0, >mean+5*std, and ==1.0 by neighbor average -------
# Copy to a working array (keep original unchanged)
image_data = np.array(corrected_data, dtype=float, copy=True)

upper_outlier = mean_val + 5.0 * std_val
saturated = np.isclose(image_data, 1.0, rtol=0, atol=0)

# Valid pixels remain as-is; others will be filled from 8-neighbors
valid = np.isfinite(image_data) & (image_data >= 0.0) & (image_data <= upper_outlier) & (~saturated)

max_passes = 3
replaced_total = 0

for _pass in range(max_passes):
    bad = ~valid
    if not bad.any():
        break

    neigh_sum = np.zeros_like(image_data, dtype=float)
    neigh_cnt = np.zeros_like(image_data, dtype=float)

    masked_vals = np.where(valid, image_data, 0.0)
    masked_ones = valid.astype(float)

    # 8-neighbor accumulation (dy, dx)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            src_y = slice(max(0,  dy), image_data.shape[0] + min(0,  dy))
            src_x = slice(max(0,  dx), image_data.shape[1] + min(0,  dx))
            dst_y = slice(max(0, -dy), image_data.shape[0] - max(0,  dy))
            dst_x = slice(max(0, -dx), image_data.shape[1] - max(0,  dx))
            neigh_sum[dst_y, dst_x] += masked_vals[src_y, src_x]
            neigh_cnt[dst_y, dst_x] += masked_ones[src_y, src_x]

    with np.errstate(invalid='ignore', divide='ignore'):
        neigh_mean = neigh_sum / neigh_cnt

    can_fill = bad & (neigh_cnt > 0)
    fallback = bad & ~can_fill

    replaced_now = int(can_fill.sum() + fallback.sum())
    replaced_total += replaced_now

    image_data[can_fill] = neigh_mean[can_fill]
    image_data[fallback] = mean_val  # rare fallback (e.g., isolated edge islands)

    # Update masks after replacements
    saturated = np.isclose(image_data, 1.0, rtol=0, atol=0)
    valid = np.isfinite(image_data) & (image_data >= 0.0) & (image_data <= upper_outlier) & (~saturated)

print(f"\nPixels replaced (total): {replaced_total:,}")

# --- AFTER: recompute stats and black/white groups ----------------------------
mean_val_a = np.nanmean(image_data)
std_val_a  = np.nanstd(image_data)
min_val_a  = np.nanmin(image_data)
max_val_a  = np.nanmax(image_data)
nan_count_a = int(np.isnan(image_data).sum())
max_count_a = int(np.sum(image_data == max_val_a))
sat_count_a = int(np.isclose(image_data, 1.0, rtol=0, atol=0).sum())

print("\n--- AFTER (cleaned image_data) ---")
print(f"Mean: {mean_val_a:.6g}")
print(f"Std:  {std_val_a:.6g}")
print(f"Min:  {min_val_a:.6g}")
print(f"Max:  {max_val_a:.6g}")
print(f"Number of pixels equal to max value ({max_val_a:.6g}): {max_count_a:,}")
print(f"Pixels exactly equal to 1.0 (saturated): {sat_count_a:,}")
print(f"NaNs present: {nan_count_a > 0} (count: {nan_count_a:,})")

# Re-run Otsu on cleaned values
vals_a = image_data[np.isfinite(image_data)]
if vals_a.size == 0:
    print("Black/White stats (after): no finite data.")
else:
    hist, bin_edges = np.histogram(vals_a, bins=256)
    bin_mids = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    prob = hist.astype(float) / hist.sum()
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * bin_mids)
    mu_t = mu[-1] if mu.size else 0.0
    denom = omega * (1.0 - omega)
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma_b2 = (mu_t * omega - mu) ** 2 / np.where(denom > 0, denom, np.nan)
    sigma_b2[np.isnan(sigma_b2)] = -np.inf
    thr_after = bin_mids[int(np.argmax(sigma_b2))]

    black_vals_a = vals_a[vals_a <  thr_after]
    white_vals_a = vals_a[vals_a >= thr_after]

    b_mean_a = float(np.nanmean(black_vals_a)) if black_vals_a.size else float('nan')
    b_std_a  = float(np.nanstd(black_vals_a))  if black_vals_a.size else float('nan')
    w_mean_a = float(np.nanmean(white_vals_a)) if white_vals_a.size else float('nan')
    w_std_a  = float(np.nanstd(white_vals_a))  if white_vals_a.size else float('nan')

    print(f"\nOtsu threshold (after): {thr_after:.6g}")
    print(f"Black squares (after) -> n={black_vals_a.size:>8}, mean={b_mean_a:.6g}, std={b_std_a:.6g}")
    print(f"White squares (after) -> n={white_vals_a.size:>8}, mean={w_mean_a:.6g}, std={w_std_a:.6g}")
    print(f"Contrast (white - black, after): {(w_mean_a - b_mean_a):.6g}")


#%% Plot checkerboard pattern and zoom-in (with red box + colorbars)
fs = 14
y0, y1 = 3000, 3400   # row indices (start:stop)
x0, x1 = 3000, 3400   # col indices (start:stop)

fig, axs = plt.subplots(1, 2, figsize=(14, 6))

# Left: full image
im_full = axs[0].imshow(image_data, cmap='gray', origin='upper')
axs[0].set_title("Original Image", fontsize=fs)
axs[0].set_xlabel("X-axis (pixels)", fontsize=fs)
axs[0].set_ylabel("Y-axis (pixels)", fontsize=fs)
# Red rectangle showing the zoomed region
rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                         fill=False, edgecolor='red', linewidth=1.5)
axs[0].add_patch(rect)
# Colorbar for full image
cbar0 = fig.colorbar(im_full, ax=axs[0])
cbar0.set_label("Intensity", fontsize=fs-2)

# Right: zoomed view (use the same color scaling as the left panel)
zoom = image_data[y0:y1, x0:x1]
im_zoom = axs[1].imshow(zoom, cmap='gray', origin='upper', norm=im_full.norm)
axs[1].set_title("Zoom-in Section of Image", fontsize=fs)
axs[1].set_xlabel("X-axis (pixels)", fontsize=fs)
axs[1].set_ylabel("Y-axis (pixels)", fontsize=fs)
# Colorbar for zoom
cbar1 = fig.colorbar(im_zoom, ax=axs[1])
cbar1.set_label("Intensity", fontsize=fs-2)

plt.tight_layout()
plt.show()
#%%
# Find corners in checkerboard
#%%
square_size=25 # [CONFIG]
corner_threshold_factor=0.003 # [CONFIG]
centroid_matrix = harris_corners_to_centroid_matrix2(image_data, square_size, corner_threshold_factor) 
centroids = compute_centroids_from_matrix2(centroid_matrix) 
new_centroid_matrix = np.zeros_like(centroid_matrix)
for (cy, cx) in centroids: 
    new_centroid_matrix[int(cy), int(cx)] = 1  




# Zoom window (edit as needed) [CONFIG]
y0, y1 = 3000, 3400   # rows 
x0, x1 = 3000, 3400   # cols
h = y1 - y0
w = x1 - x0


fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])

# --- Three panels: (1) Original, (2) Centroids on original, (3) Zoom overlay ---
fs = 14

# 1) Original image -------------------------------------------------------------
ax0 = fig.add_subplot(gs[0, 0])
im0 = ax0.imshow(image_data, cmap='gray', origin='upper')
ax0.set_title("Original image", fontsize=fs)
ax0.set_xlabel("X-axis (pixels)", fontsize=fs)
ax0.set_ylabel("Y-axis (pixels)", fontsize=fs)
# red box shows the zoom area used in panel 3
ax0.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                fill=False, edgecolor='red', linewidth=1.5))

# 2) Centroids on original image -----------------------------------------------
ax1 = fig.add_subplot(gs[0, 1])
ax1.imshow(image_data, cmap='gray', origin='upper', norm=im0.norm)  # same contrast as panel 1
ax1.set_title("Centroids on original image", fontsize=fs)
ax1.set_xlabel("X-axis (pixels)", fontsize=fs)
ax1.set_ylabel("Y-axis (pixels)", fontsize=fs)
if len(centroids):
    cy, cx = zip(*centroids)  # (y, x)
    ax1.scatter(cx, cy, s=16, c='red', edgecolors='black', linewidths=0.4, alpha=0.9)

# 3) Centroids on original image (zoom in) -------------------------------------
ax2 = fig.add_subplot(gs[1, :])  # span both columns
zoom_img = image_data[y0:y1, x0:x1]
ax2.imshow(zoom_img, cmap='gray', origin='upper', norm=im0.norm)    # same contrast
ax2.set_title("Centroids on original image (zoom in)", fontsize=fs)
ax2.set_xlabel("X-axis (local pixels)", fontsize=fs)
ax2.set_ylabel("Y-axis (local pixels)", fontsize=fs)

# overlay centroids inside the zoom window (shift to local coords)
if len(centroids):
    pts = [(y - y0, x - x0) for (y, x) in centroids if (y0 <= y < y1) and (x0 <= x < x1)]
    if pts:
        ys, xs = zip(*pts)
        ax2.scatter(xs, ys, s=20, c='red', edgecolors='black', linewidths=0.4, alpha=0.95)

# remove extra whitespace in the zoom panel
ax2.set_xlim(0, w - 1)
ax2.set_ylim(h - 1, 0)               # origin='upper'
ax2.set_aspect('equal', adjustable='box')
ax2.margins(0)

plt.tight_layout()
plt.show()

#%%
# Group centroid matrix into horizontal and vertical lines
#%%
# Calculate the median dot-size and the median distance of two nearest dots.
mat1 = np.nan_to_num(new_centroid_matrix, nan=0, posinf=0, neginf=0)
(height, width) = mat1.shape
(dot_size, dot_dist) = calc_size_distance(mat1, ratio=0.3)
print("Median size of dots: {0}\nMedian distance between two dots: {1}".format(
    dot_size, dot_dist))
#%%
# Calculate the horizontal slope and the vertical slope of the grid.
hor_slope = calc_hor_slope(mat1, ratio=0.01) # [CONFIG]
ver_slope = calc_ver_slope(mat1, ratio=0.01) # [CONFIG]
print("Horizontal slope: {0}\nVertical slope: {1}".format(hor_slope, ver_slope))
#%%
print("Grouping. This may take a while")
# Group dots into horizontal lines and vertical lines.
list_hor_lines = group_dots_hor_lines(mat1, hor_slope, dot_dist, ratio=0.30, 
                                           num_dot_miss=15, accepted_ratio=0.75) # [CONFIG]
list_ver_lines = group_dots_ver_lines(mat1, ver_slope, dot_dist, ratio=0.30,
                                           num_dot_miss=15, accepted_ratio=0.75) # [CONFIG]


# Remove residual dots.
list_hor_lines = remove_residual_dots_hor(list_hor_lines, hor_slope, residual=2.5)
list_ver_lines = remove_residual_dots_ver(list_ver_lines, ver_slope, residual=2.5)

# Plot the grouping in each
colors_hor = itertools.cycle(['red', 'blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow'])
# First figure: Original image with grouped horizontal dots
fig1 = plt.figure(figsize=(10, 6))
plt.imshow(image_data, cmap='gray')
for line in list_hor_lines:
    plt.plot(line[:, 1], line[:, 0], '-o', markersize=4, color=next(colors_hor))  # Assign next color
plt.title("Original Image with Grouped Horizontal Dots", fontsize=fs)
plt.xlabel("X-axis (pixels)", fontsize=fs)
plt.ylabel("Y-axis (pixels)", fontsize=fs)
plt.show()  # Show the first figure

# Define a new color cycle for vertical lines
colors_ver = itertools.cycle(['red', 'blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow'])

# Second figure: Original image with grouped vertical dots
fig2 = plt.figure(figsize=(10, 6))
plt.imshow(image_data, cmap='gray')
for line in list_ver_lines:
    plt.plot(line[:, 1], line[:, 0], '-o', markersize=4, color=next(colors_ver))  # Assign next color
plt.title("Original Image with Grouped Vertical Dots", fontsize=fs)
plt.xlabel("X-axis (pixels)", fontsize=fs)
plt.ylabel("Y-axis (pixels)", fontsize=fs)
plt.show()  # Show the second figure

lengths_hor = [len(list_hor_lines[i]) for i in range(len(list_hor_lines))]
lengths_ver = [len(list_ver_lines[i]) for i in range(len(list_ver_lines))]
# Plot the lengths
plt.figure(figsize=(10, 6))
plt.plot(lengths_hor, marker='o', color='r', label='Horizontal Lines')
plt.plot(lengths_ver, marker='o', color='b', label='Vertical Lines')
# Title and axis labels
plt.title('Length of Arrays in Grouped Vertical and Horizontal Dots', fontsize=fs)
plt.xlabel('Index i', fontsize=fs)
plt.ylabel('Length of Arrays', fontsize=fs)
# Add a grid
plt.grid(True)
# Add legend
plt.legend()
# Show the plot
plt.show()

#%%
perspective = True # Correct perspective distortion if True
# Check if the distortion is significant.
list_hor_data = calc_residual_hor(list_hor_lines, 0.0, 0.0)
list_ver_data = calc_residual_ver(list_ver_lines, 0.0, 0.0)
print("Checking horizontal")
check1 = check_distortion(list_hor_data)
print("Checking vertical")
check2 = check_distortion(list_ver_data)
if (not check1) and (not check2):
    print("!!! Distortion is not significant !!!")

# Optional: correct perspective effect. Only available from Discorpy 1.4
if perspective is True:
    try:
        list_hor_lines, list_ver_lines = regenerate_grid_points_parabola(
            list_hor_lines, list_ver_lines, perspective=perspective)
    except AttributeError:
        raise ValueError("Perspective correction only available "
                         "from Discorpy 1.4!!!")
        
# Plotting the residuals for horizontal lines
plt.figure(figsize=(10, 6))
plt.plot(list_hor_data[:, 0], list_hor_data[:, 1], 'r.', label='Horizontal Residuals', markersize=4)
plt.title('Residuals of Horizontal Lines', fontsize=14)
plt.xlabel('Radius (pixels)', fontsize=12)
plt.ylabel('Residual (pixels)', fontsize=12)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Plotting the residuals for vertical lines
plt.figure(figsize=(10, 6))
plt.plot(list_ver_data[:, 0], list_ver_data[:, 1], 'b.', label='Vertical Residuals', markersize=4)
plt.title('Residuals of Vertical Lines', fontsize=14)
plt.xlabel('Radius (pixels)', fontsize=12)
plt.ylabel('Residual (pixels)', fontsize=12)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()



#%%
# Find Center of Distortion
#%%
# Calculate the center of distortion. xcenter is the center from the left
# of the image. ycenter is the center from the top of the image.
(xcenter, ycenter) = find_cod_coarse(list_hor_lines, list_ver_lines)
print("\nCenter of distortion (Coarse):\nx-center (from the left of the image): "
      "{0}\ny-center (from the top of the image): {1}\n".format(
        xcenter, ycenter))

# Use bailey-search to find CoD.
(xcenter, ycenter) = find_cod_bailey(list_hor_lines, list_ver_lines, iteration=300)
print("\nCenter of distortion (Bailey):\nx-center (from the left of the image): "
      "{0}\ny-center (from the top of the image): {1}\n".format(
        xcenter, ycenter))

# Use fine-search if there's no perspective distortion.
(xcenter, ycenter) = find_cod_fine(list_hor_lines, list_ver_lines, xcenter, ycenter, dot_dist)
print("\nCenter of distortion (Fine):\nx-center (from the left of the image): "
      "{0}\ny-center (from the top of the image): {1}\n".format(
        xcenter, ycenter))

#xcenter, ycenter = find_cod_robust(list_hor_lines, list_ver_lines)
#print("\nCenter of distortion (robust):\nx-center (from the left of the image): "
#      "{0}\ny-center (from the top of the image): {1}\n".format(
#        xcenter, ycenter))


#xcenter, ycenter = find_cod_refined(list_hor_lines, list_ver_lines)
#print("\nCenter of distortion (refined):\nx-center (from the left of the image): "
#      "{0}\ny-center (from the top of the image): {1}\n".format(
#        xcenter, ycenter))


#xcenter, ycenter  = find_cod_high_precision(list_hor_lines, list_ver_lines)
#print("\nCenter of distortion (High-precision):\nx-center (from the left of the image): "
#      "{0}\ny-center (from the top of the image): {1}\n".format(
#        xcenter, ycenter))

#xcenter, ycenter = find_cod_iterative_refined(list_hor_lines, list_ver_lines)
#print("\nCenter of distortion (iterative):\nx-center (from the left of the image): "
#      "{0}\ny-center (from the top of the image): {1}\n".format(
#        xcenter, ycenter))

#%%
# Calculate and apply distortion field
#%%
num_coef = 5  # Number of polynomial coefficients
# Calculate distortion coefficients of a backward-from-forward model.
print("Calculate distortion coefficients...")
list_ffact, list_bfact = calc_coef_backward_from_forward(list_hor_lines,
                                                              list_ver_lines,
                                                              xcenter, ycenter,
                                                              num_coef,threshold=5.8) # 

# Apply field distortion correction
indices = compute_indices(xcenter, ycenter, list_bfact, corrected_data.shape) # New function. Get distortion indicies
corrected_mat = unwarp_image_backward_tester(image_data, indices) # New function. Apply distortion field. This should be called on each projection



# Check the correction results. #unwarp_line_backward or unwarp_line_forward
list_uhor_lines = unwarp_line_backward(list_hor_lines, xcenter, ycenter,
                                            list_bfact)
list_uver_lines = unwarp_line_backward(list_ver_lines, xcenter, ycenter,
                                            list_bfact)

list_hor_data = calc_residual_hor(list_uhor_lines, xcenter, ycenter)
list_ver_data = calc_residual_ver(list_uver_lines, xcenter, ycenter)

print("Checking horizontal")
check1 = check_distortion(list_hor_data) # This line checks if the percentage of residuals greater than 1.0 exceeds 15%
print("Checking vertical")
check2 = check_distortion(list_ver_data) # This line checks if the percentage of residuals greater than 1.0 exceeds 15%

if check1 or check2:
    print("!!! OBS: Correction results are not at sub-pixel accuracy !!!")
else: 
    print("Correction results are at sub-pixel accuracy.")




# Plot the corrected image
plt.figure(figsize=(8, 6))
plt.imshow(corrected_mat, cmap='gray')
plt.title('Corrected Image', fontsize=14)
plt.xlabel('X-axis (pixels)', fontsize=12)
plt.ylabel('Y-axis (pixels)', fontsize=12)
plt.colorbar(label='Intensity')  # Optional: Add colorbar for intensity scale
plt.tight_layout()
plt.show()

# Plot the difference between the corrected and original image
plt.figure(figsize=(8, 6))
plt.imshow(np.abs(corrected_mat - image_data), cmap='hot')  # Hot colormap for better visibility
plt.title('Difference Between Corrected and Original Image', fontsize=14)
plt.xlabel('X-axis (pixels)', fontsize=12)
plt.ylabel('Y-axis (pixels)', fontsize=12)
plt.colorbar(label='Intensity Difference')  # Optional: Add colorbar for difference scale
plt.tight_layout()
plt.show()

# Plotting the residuals for horizontal lines
plt.figure(figsize=(10, 6))
plt.plot(list_hor_data[:, 0], list_hor_data[:, 1], 'r.', label='Horizontal Residuals', markersize=4)
plt.title('Residuals of Horizontal Lines after correction', fontsize=14)
plt.xlabel('Radius (pixels)', fontsize=12)
plt.ylabel('Residual (pixels)', fontsize=12)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Plotting the residuals for vertical lines
plt.figure(figsize=(10, 6))
plt.plot(list_ver_data[:, 0], list_ver_data[:, 1], 'b.', label='Vertical Residuals', markersize=4)
plt.title('Residuals of Vertical Lines after correction', fontsize=14)
plt.xlabel('Radius (pixels)', fontsize=12)
plt.ylabel('Residual (pixels)', fontsize=12)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# Plot for the horizontal lines (nearest to ycenter, top, and bottom)
fig1 = plt.figure(figsize=(10, 6))

# Find the horizontal line closest to ycenter
nearest_line = min(list_hor_lines, key=lambda line: abs(np.mean(line[:, 0]) - ycenter))

# Normalize the y-values of the nearest horizontal line
nearest_line_normalized = nearest_line.copy()
nearest_line_normalized[:, 0] -= nearest_line[0, 0]  # Subtract the first y value to normalize

# Plot the nearest line (near ycenter) in blue
plt.plot(nearest_line_normalized[:, 1], nearest_line_normalized[:, 0], '-o', markersize=4, color='blue', label='Nearest to ycenter')

# Normalize the y-values of the top horizontal line
top_line = list_hor_lines[-30]
top_line_normalized = top_line.copy()
top_line_normalized[:, 0] -= top_line[0, 0]  # Subtract the first y value to normalize
plt.plot(top_line_normalized[:, 1], top_line_normalized[:, 0], '-o', markersize=4, color='red', label='Line near the Top')

# Normalize the y-values of the bottom horizontal line
bottom_line = list_hor_lines[30]
bottom_line_normalized = bottom_line.copy()
bottom_line_normalized[:, 0] -= bottom_line[0, 0]  # Subtract the first y value to normalize
plt.plot(bottom_line_normalized[:, 1], bottom_line_normalized[:, 0], '-o', markersize=4, color='green', label='Line near the Bottom')

# Adjust the axis to match the image orientation
plt.gca().invert_yaxis()  # Invert the y-axis to match the image coordinates (top to bottom)
plt.gca().set_aspect('auto', adjustable='box')  # Adjust aspect ratio if needed

# Adding title and labels
plt.title("Grouped Horizontal Dots (Nearest to ycenter, Top and Bottom) Normalized to the ycenter", fontsize=14)
plt.xlabel("X-axis (pixels)", fontsize=12)
plt.ylabel("Y-axis (pixels)", fontsize=12)

# Rotate the y-axis ticks by 90 degrees
plt.tick_params(axis='y', rotation=90)
plt.legend(fontsize=fs)
plt.show()

# Plot for the vertical lines (nearest to xcenter, left, and right)
fig2 = plt.figure(figsize=(10, 6))

# Find the vertical line closest to xcenter
nearest_ver_line = min(list_ver_lines, key=lambda line: abs(np.mean(line[:, 1]) - xcenter))

# Normalize the x-values of the nearest vertical line
nearest_ver_line_normalized = nearest_ver_line.copy()
nearest_ver_line_normalized[:, 1] -= nearest_ver_line[0, 1]  # Subtract the first x value to normalize

# Plot the nearest vertical line (near xcenter) in cyan
plt.plot(nearest_ver_line_normalized[:, 1], nearest_ver_line_normalized[:, 0], '-o', markersize=4, color='blue', label='Nearest to xcenter')

# Normalize the x-values of the left vertical line
top_ver_line = list_ver_lines[-30]
top_ver_line_normalized = top_ver_line.copy()
top_ver_line_normalized[:, 1] -= top_ver_line[0, 1]  # Subtract the first x value to normalize
plt.plot(top_ver_line_normalized[:, 1], top_ver_line_normalized[:, 0], '-o', markersize=4, color='red', label='Line near the Left')

# Normalize the x-values of the right vertical line
bottom_ver_line = list_ver_lines[30]
bottom_ver_line_normalized = bottom_ver_line.copy()
bottom_ver_line_normalized[:, 1] -= bottom_ver_line[0, 1]  # Subtract the first x value to normalize
plt.plot(bottom_ver_line_normalized[:, 1], bottom_ver_line_normalized[:, 0], '-o', markersize=4, color='green', label='Line near the Right')

# Invert the y-axis to match the image coordinates (top to bottom)
plt.gca().invert_yaxis()

# Rotate the y-axis ticks by 90 degrees
plt.tick_params(axis='y', rotation=90)

# Adding title and labels
plt.title("Grouped Vertical Dots (Nearest to xcenter, Left and Right) Normalized to the xcenter", fontsize=14)
plt.xlabel("X-axis (pixels)", fontsize=12)
plt.ylabel("Y-axis (pixels)", fontsize=12)
plt.legend(fontsize=fs)
plt.show()


# Plot for the corrected horizontal lines (nearest to ycenter, top, and bottom)
fig1 = plt.figure(figsize=(10, 6))

# Find the corrected horizontal line closest to ycenter
nearest_line = min(list_uhor_lines, key=lambda line: abs(np.mean(line[:, 0]) - ycenter))

# Normalize the y-values of the nearest corrected horizontal line
nearest_line_normalized = nearest_line.copy()
nearest_line_normalized[:, 0] -= nearest_line[0, 0]  # Subtract the first y value to normalize

# Plot the nearest corrected line (near ycenter) in blue
plt.plot(nearest_line_normalized[:, 1], nearest_line_normalized[:, 0], '-o', markersize=4, color='blue', label='Nearest to ycenter')

# Normalize the y-values of the top corrected line
top_line = list_uhor_lines[-30]
top_line_normalized = top_line.copy()
top_line_normalized[:, 0] -= top_line[0, 0]  # Subtract the first y value to normalize
plt.plot(top_line_normalized[:, 1], top_line_normalized[:, 0], '-o', markersize=4, color='red', label='Line near the Top')

# Normalize the y-values of the bottom corrected line
bottom_line = list_uhor_lines[30]
bottom_line_normalized = bottom_line.copy()
bottom_line_normalized[:, 0] -= bottom_line[0, 0]  # Subtract the first y value to normalize
plt.plot(bottom_line_normalized[:, 1], bottom_line_normalized[:, 0], '-o', markersize=4, color='green', label='Line near the Bottom')

# Adjust the axis to match the image orientation
plt.gca().invert_yaxis()  # Invert the y-axis to match the image coordinates (top to bottom)
plt.gca().set_aspect('auto', adjustable='box')  # Adjust aspect ratio if needed
plt.title("Corrected Horizontal Dots (Nearest to ycenter, Top and Bottom) Normalized to the ycenter", fontsize=14)
plt.xlabel("X-axis (pixels)", fontsize=12)
plt.ylabel("Y-axis (pixels)", fontsize=12)

# Rotate the y-axis ticks by 90 degrees
plt.tick_params(axis='y', rotation=90)
plt.legend(fontsize=fs)
plt.show()

# Plot for the corrected vertical lines (nearest to xcenter, left, and right)
fig2 = plt.figure(figsize=(10, 6))
# Find the corrected vertical line closest to xcenter
nearest_ver_line = min(list_uver_lines, key=lambda line: abs(np.mean(line[:, 1]) - xcenter))
# Normalize the x-values of the nearest corrected vertical line
nearest_ver_line_normalized = nearest_ver_line.copy()
nearest_ver_line_normalized[:, 1] -= nearest_ver_line[0, 1]  # Subtract the first x value to normalize

# Plot the nearest corrected vertical line (near xcenter) in cyan
plt.plot(nearest_ver_line_normalized[:, 1], nearest_ver_line_normalized[:, 0], '-o', markersize=4, color='blue', label='Nearest to xcenter')

# Normalize the x-values of the left corrected vertical line
top_ver_line = list_uver_lines[-30]
top_ver_line_normalized = top_ver_line.copy()
top_ver_line_normalized[:, 1] -= top_ver_line[0, 1]  # Subtract the first x value to normalize
plt.plot(top_ver_line_normalized[:, 1], top_ver_line_normalized[:, 0], '-o', markersize=4, color='red', label='Line near the Left')

# Normalize the x-values of the right corrected vertical line
bottom_ver_line = list_uver_lines[30]
bottom_ver_line_normalized = bottom_ver_line.copy()
bottom_ver_line_normalized[:, 1] -= bottom_ver_line[0, 1]  # Subtract the first x value to normalize
plt.plot(bottom_ver_line_normalized[:, 1], bottom_ver_line_normalized[:, 0], '-o', markersize=4, color='green', label='Line near the Right')

# Invert the y-axis to match the image coordinates (top to bottom)
plt.gca().invert_yaxis()

# Rotate the y-axis ticks by 90 degrees
plt.tick_params(axis='y', rotation=90)
plt.title("Corrected Vertical Dots (Nearest to xcenter, Left and Right) Normalized to the xcenter", fontsize=14)
plt.xlabel("X-axis (pixels)", fontsize=12)
plt.ylabel("Y-axis (pixels)", fontsize=12)
plt.legend(fontsize=fs)
plt.show()


#%%
factor0 = list_bfact[0]
factor1 = list_bfact[1]
factor2 = list_bfact[2]
factor3 = list_bfact[3]
factor4 = list_bfact[-1]

# Image size
height, width = np.shape(image_data)
# Generate coordinate grid
X, Y = np.meshgrid(np.arange(width), np.arange(height))
# Compute radial distance from distortion center
R = np.sqrt((X - xcenter)**2 + (Y - ycenter)**2)
# Compute scale factor as polynomial of R
scale = (
    factor0
    + factor1 * R
    + factor2 * R**2
    + factor3 * R**3
    + factor4 * R**4)
# Compute displacement magnitude = |1 - scale| * r
displacement = np.abs(1 - scale) * R
# Plot the distortion field
plt.figure(figsize=(12, 8))
im = plt.imshow(displacement, cmap='turbo', origin='upper')
cbar = plt.colorbar(im, label='Distortion Magnitude [pixels]', shrink=0.8, pad=0.02)
cbar.ax.tick_params(labelsize=12)
plt.xlabel('X (pixels)', fontsize=14)
plt.ylabel('Y (pixels)', fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.title("Theoretical Radial Distortion Field", fontsize=16)
plt.tight_layout()
plt.show()
#%%
# Save distortion field coefficients and indices
#%%
if save_output:
    # Save indices to HDF5 file
    with h5py.File(output_base + 'distortion_indices.h5', 'w') as f:
        f.create_dataset('exchange/geom_indices', data=indices, compression='gzip')

    # Save distortion field coefficients
    losa.save_metadata_txt(output_base + "distortion_coefficients.txt", xcenter, ycenter, list_bfact)
    print("Distortion field coefficients and indices are saved.")
else: 
    print("Distortion field coefficients and indices are NOT saved.")

