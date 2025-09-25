import os
os.chdir(r"C:\Users\nige\OneDrive - Danmarks Tekniske Universitet\Dokumenter\Postdoc\Projects\Phase retrieval\GitHub")
from phase_retrieval_functions import *
from optical_constants import oc


# Change to your local directory:
os.chdir(r"C:\Users\nige\OneDrive - Danmarks Tekniske Universitet\Dokumenter\Postdoc\Projects\Detector paper\20250225 beamtimedata\process\field_corrected")
from distortion_functions import *
fnames = ['hv_pattern_100frames_500ms_corrected.h5'] # Horizontal vertical pattern
n = 10000 # number of pixels. 
with h5py.File(fnames[0], 'r') as file:
    image_data = file['corrected/image']
    hv_pattern = image_data[0:n,0:n]


fs=14    
# Create the subplots
fig, axs = plt.subplots(1, 2, figsize=(14, 6))

# Plot the full corrected data
im = axs[0].imshow(hv_pattern, cmap='gray')
axs[0].set_title("Original image",fontsize=fs)
axs[0].set_xlabel("X-axis (pixels)",fontsize=fs)
axs[0].set_ylabel("Y-axis (pixels)",fontsize=fs)

# Plot a cropped section of the corrected data
axs[1].imshow(hv_pattern[700:5300,4800:9300], cmap='gray')
axs[1].set_title("Zoom-in Section of Original Image",fontsize=fs)
axs[1].set_xlabel("X-axis (pixels)",fontsize=fs)
axs[1].set_ylabel("Y-axis (pixels)",fontsize=fs)
plt.tight_layout()
plt.show()




# Some images are saved. Select where you want them to be saved: 
output_base = "../"
# Select data


#%%
os.chdir(r"C:\Users\nige\OneDrive - Danmarks Tekniske Universitet\Dokumenter\Postdoc\Projects\Phase retrieval\Github")

energy = 19.55  # [keV] x-ray energy   
PLANCK_CONSTANT = 4.135667696e-18  # [keV*s]
SPEED_OF_LIGHT = 299792458  # [m/s]
wlen = PLANCK_CONSTANT * SPEED_OF_LIGHT/energy
density_Au = 19.3 # g/cm**3
density_SiN = 3.44 # g/cm**3

elements_Au = ['Au'] # 
elements_SiN = ['Si','N'] # from CXRO transmission calculator

z_Au = 1500 # Thickness of gold [nm]    or 500 Å  = 0.05 mu, maybe 1.6 mu # plus minus 10 %
z_SiN = 1000 # Thickness of silicon [nm]

number_of_atoms_Au = [1]
number_of_atoms_SiN = [3,4]
oc_source = r"oc_source/NIST/"

wavelength = energy2wavelength(energy*10**3) # nm
#os.chdir(r"oc_source")
n_Au = oc(wavelength,density_Au,number_of_atoms_Au,elements_Au, oc_source)     
beta = n_Au.imag
delta = n_Au.real

n_SiN = oc(wavelength,density_SiN,number_of_atoms_SiN,elements_SiN, oc_source)    

phi_Au = (-2*np.pi*(1-n_Au.real)*(z_Au*1e-09))/(wavelength*1e-9) #- (n_Au.imag*z_Au) #  [m]
phi_SiN = (-2*np.pi*(1-n_SiN.real)*(z_SiN*1e-09))/(wavelength*1e-9) #- (n_SiN.imag*z_SiN)#   [m]
print("Phase difference for Au:"+str(phi_Au))

beta = n_Au.imag
delta = 1-n_Au.real

#%%


detector_pixelsize = 0.00000375/5.4 # m      

SDD = 18 # mm sample to detector distance
FDD= 6730 # mm, focus to detector distance
# M = Focus-to-detector distance (FDD) / Focus-to-Object distance FOD
FOD = FDD - SDD
magnification = FDD / FOD
print("magnification="+str(magnification))
voxelsize = detector_pixelsize/magnification  # m, object voxel size
fx = np.fft.fftfreq(n,d=voxelsize)
[fx,fy] = np.meshgrid(fx,fx)

#%%
image = hv_pattern
rad = image
dist = 0.014  # in meters
Rm = np.zeros((n, n, len([dist]))) 
degCoh = np.ones((n, n, len([dist])))
OptTrnFunc = np.ones((n, n))
for i in range(0,len([dist])):
    Rm[:,:,i] = degCoh[:,:,i] * OptTrnFunc

Sd_Paganin = Paganin(rad, wlen, dist, delta, beta, fx, fy, Rm)  
#%%
fig, ax = plt.subplots(1,1)
im=ax.imshow(Sd_Paganin)
ax.set_ylabel(r"Distance (pixels)", fontsize = fs)
ax.set_xlabel(r"Distance (pixels)", fontsize = fs)
cbar = fig.colorbar(im, ax=ax)
cbar.set_label('Phase (rads)', fontsize=fs, labelpad=-0)
cbar.ax.tick_params(labeltop=True, labelbottom=True)
fig.tight_layout()



fig, ax = plt.subplots(1,1)
im=ax.imshow(Sd_Paganin[500:5200,4800:9500])
ax.set_ylabel(r"Distance (pixels)", fontsize = fs)
ax.set_xlabel(r"Distance (pixels)", fontsize = fs)
cbar = fig.colorbar(im, ax=ax)
cbar.set_label('Phase (rads)', fontsize=fs, labelpad=-0)
cbar.ax.tick_params(labeltop=True, labelbottom=True)
#add_scale_bar(ax, length_in_um=681, position=(1000, cropped.shape[0] - 100), magnification=magnification)
fig.tight_layout()

#%%
fig, ax = plt.subplots(1,1)
im=ax.imshow(Sd_Paganin[4475:4780,8555:8855])
ax.set_ylabel(r"Distance (pixels)", fontsize = fs)
ax.set_xlabel(r"Distance (pixels)", fontsize = fs)
cbar = fig.colorbar(im, ax=ax)
cbar.set_label('Phase (rads)', fontsize=fs, labelpad=-0)
cbar.ax.tick_params(labeltop=True, labelbottom=True)
fig.tight_layout()


#%%
phase_map_area =Sd_Paganin[4470:4780,8555:8855]
#plt.imshow(phase_map_area)
result = calculate_resolution(phase_map_area , detector_pixelsize, magnification)
print('Resolution [μm]:'+str(((result[1]+result[3])/2)*10**6))

result = calculate_resolution(phase_map_area , 0.694, magnification)
print('Resolution [μm]:'+str(((result[1]+result[3])/2)))
#phase = calculate_average_height(phase_map_area)
#print('Max Min Phase, area 1='+str(phase))
#new_phase = calculate_matrix_height_difference(phase_map_area)
#print(new_phase)


#%%

image = Sd_Paganin[4470:4780,8555:8855]
matrix = np.copy(image)
start_point = (210,5) # (y,x)  (354,356)
end_point = ( 210,170) #(y,x)
line_width = 7 # Specify the width of the line
#start_point = (430,252) # (y,x)
#end_point = ( 792,272) #(y,x)
#line_width = 91 # Specify the width of the line
# Call the function to draw parallel lines
line_points, x, y = draw_parallel_lines(matrix, start_point, end_point, line_width)
line_values= np.mean(image[y[:],x[:]],axis=0)

start_point_vertical = (13,210) # (y,x)  (354,356)
end_point_vertical = (178,210) #(y,x)
line_points_vertical, x_vertical, y_vertical = draw_parallel_lines(matrix, start_point_vertical, end_point_vertical, line_width)
line_values_vertical= np.mean(image[y_vertical[:],x_vertical[:]],axis=0)




fig, ax = plt.subplots(1,1)
ax.plot(line_values,'-*',linewidth=1,label='Data', color='red')
#ax.set_yscale('log')
ax.set_xlabel(r"Distance (pixels)", fontsize = fs)
ax.set_ylabel(r"$\tilde{\phi}(f)$", fontsize = fs)
ax.grid()
ax.text(0.1, 0.7, r'3.0 $\mathrm{\mu}$m', transform=ax.transAxes,
        fontsize=15, verticalalignment='top')
ax.text(0.39, 0.7, r'2.0 $\mathrm{\mu}$m', transform=ax.transAxes,
        fontsize=15, verticalalignment='top')
ax.text(0.58, 0.8, r'1.5 $\mathrm{\mu}$m', transform=ax.transAxes,
        fontsize=15, verticalalignment='top')
ax.text(0.73, 0.9, r'1.0 $\mathrm{\mu}$m', transform=ax.transAxes,
        fontsize=15, verticalalignment='top')
ax.text(0.025, 0.07, r'(a)', transform=ax.transAxes,
        fontsize=16, verticalalignment='top')
ax.set_xlim([0, 164])
ax.set_ylim([-0.57, -0.09])
ax.tick_params(axis='both', which='major', labelsize=12)
fig.tight_layout()




fig, ax = plt.subplots(1,1)
ax.plot(line_values_vertical,'-*',linewidth=1,label='Data', color='blue')
#ax.set_yscale('log')
ax.set_xlabel(r"Distance (pixels)", fontsize = fs)
ax.set_ylabel(r"$\tilde{\phi}(f)$", fontsize = fs)
ax.grid()
ax.text(0.1, 0.7, r'3.0 $\mathrm{\mu}$m', transform=ax.transAxes,
        fontsize=15, verticalalignment='top')
ax.text(0.39, 0.7, r'2.0 $\mathrm{\mu}$m', transform=ax.transAxes,
        fontsize=15, verticalalignment='top')
ax.text(0.58, 0.8, r'1.5 $\mathrm{\mu}$m', transform=ax.transAxes,
        fontsize=15, verticalalignment='top')
ax.text(0.73, 0.9, r'1.0 $\mathrm{\mu}$m', transform=ax.transAxes,
        fontsize=15, verticalalignment='top')
ax.text(0.025, 0.07, r'(b)', transform=ax.transAxes,
        fontsize=16, verticalalignment='top')
ax.set_xlim([0, 164])
ax.set_ylim([-0.57, -0.09])
ax.tick_params(axis='both', which='major', labelsize=14)
fig.tight_layout()


# Constants (make sure these match your earlier definitions)
magnification = 1.0020845741512805
detector_pixelsize = 0.00000375 / 5.4  # meters → per pixel
pixel_size_um = detector_pixelsize * 1e6  # convert to micrometers
# Function to add a scale bar
def add_scale_bar(ax, length_in_um, position=(50, 280), color='white', linewidth=2, magnification=1):
    pixel_size = pixel_size_um / magnification
    pixel_length = length_in_um / pixel_size

    # Draw the scale bar as a rectangle
    rect = patches.Rectangle(position, pixel_length, 10, linewidth=linewidth,
                             edgecolor=color, facecolor=color)
    ax.add_patch(rect)

    # Add text label
    ax.text(position[0] + pixel_length / 2, position[1] - 5, f'{length_in_um} µm',
            ha='center', va='bottom', color=color, fontsize=14)
# Add scale bar of 30 µm near the bottom

fs=18
fig, ax = plt.subplots(1,1)
im=ax.imshow(image)
ax.plot(x,y, 'r.' )
ax.plot(x_vertical,y_vertical, 'b.' )
ax.set_ylabel(r"Distance (pixels)", fontsize = fs)
ax.set_xlabel(r"Distance (pixels)", fontsize = fs)
cbar = fig.colorbar(im, ax=ax)
cbar.ax.tick_params(labelsize=14)
cbar.set_label(r"$\tilde{\phi}(f)$", fontsize=fs, labelpad=2)
cbar.ax.tick_params(labeltop=True, labelbottom=True)
add_scale_bar(ax, length_in_um=100, position=(140, image.shape[0] - 20), magnification=magnification)
ax.tick_params(axis='both', which='major', labelsize=14)
ax.text(0.02, 0.15, r'(c)', transform=ax.transAxes,
        fontsize=16, verticalalignment='top')
fig.tight_layout()

