import numpy as np
import scipy.differentiate as sp_differentiate
import time

# introduce multithreading
import os
import matplotlib
from matplotlib import cm
import matplotlib.pyplot as plt 
matplotlib.use('Agg')
import multiprocessing

#dependencies (other files in repo)
from console_colors import bcolors
import sequential_renderer

# %matplotlib qt
# for interactive 3D axes
# to use this, use an interactive python shell such as in Spyder

class Point:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
        
    def __add__(self, other):
        return Point(self.x+other.x, self.y + other.y, self.z + other.z)
    
    def to_tuple(self):
        return (self.x, self.y, self.z)
    
    def to_tuple_2d(self):
        return (self.x, self.y)

# returns partial derivative of given func defined with n variables, w.r.t 'var_id'th variable
# this is quite an expensive function but I'm going for accuracy here and my dataset isn't too large
def partial_derivative(func, var_id:int, point:Point) -> np.ndarray:
    return sp_differentiate.derivative(func, point.to_tuple()).df[var_id]
        
# surface equation: 
# R^2 --> R
def surface(x=0, y=0) -> np.ndarray:
    # to handle numerical errors such as imaginary numbers and division by zero
    with np.errstate(**{'invalid':'ignore'}):
        return np.sqrt(9-x**2-y**2)

# plotting preferences
plot_range = 4
plot_quality = 100

theme_color = 'cornflowerblue'
theme_colormap = cm.PuBu 

theme_font_family = 'Times New Roman'
theme_font_color = 'white'
theme_font_weight = 'normal'
theme_font_size = 12

# metadata for mplstylesheet
theme_font_data = {
    'family':theme_font_family,
    'color':theme_font_color,
    'weight':theme_font_weight,
    'size':theme_font_size
}
np.random.seed(19680801)

# animation properties
anim_title = 'Surface Normals via Div'
anim_extension = 'mp4'
anim_frame_save_path = r"C:\Users\lenovo\Documents\Python\Movies\Animation 5"
anim_total_frames = 750
anim_fps = 60
anim_dpi=200
elevation_max = 14

# ensure frame save path exists
if not os.path.exists(anim_frame_save_path):
    os.makedirs(anim_frame_save_path)

# worker_assigned_ and axis assigned to individual worker
worker_assigned_fig = None
worker_assigned_axes = None
def worker_task():
    global worker_assigned_fig, worker_assigned_axes    
    # get points
    # for scalar function Z(x, y), output is simply projected as height along Z axis

    # worker_assigned_axes and surface preferences
    worker_assigned_fig = plt.figure()
    worker_assigned_axes = worker_assigned_fig.add_subplot(projection='3d')

    # set up worker_assigned_ visuals 
    worker_assigned_fig.set_facecolor('black')

    worker_assigned_axes.set_title('Surface normals via Divergence of explicitly defined surface', fontdict=theme_font_data)
    worker_assigned_axes.grid(False)

    # labels and worker_assigned_axes limits
    worker_assigned_axes.set_xlabel('X', fontname=theme_font_family)
    worker_assigned_axes.set_ylabel('Y', fontname=theme_font_family)
    worker_assigned_axes.set_zlabel('Z', fontname=theme_font_family)
    worker_assigned_axes.set_xlim(-plot_range, plot_range)
    worker_assigned_axes.set_ylim(-plot_range, plot_range)
    worker_assigned_axes.set_zlim(-plot_range, plot_range)

    # face color
    worker_assigned_axes.set_facecolor('black')

    # worker_assigned_axes tick colors
    worker_assigned_axes.tick_params(axis='x', colors=theme_color, labelfontfamily=theme_font_family)
    worker_assigned_axes.tick_params(axis='y', colors=theme_color, labelfontfamily=theme_font_family)
    worker_assigned_axes.tick_params(axis='z', colors=theme_color, labelfontfamily=theme_font_family)

    # set colors and pane colors for each worker_assigned_axes
    for axis in [worker_assigned_axes.xaxis, worker_assigned_axes.yaxis, worker_assigned_axes.zaxis]:
        axis.line.set_color(theme_color)
        axis.set_pane_color('black')
        axis.label.set_color(theme_color)

    # initialize a sample point
    sample_point = Point(2, 1, 0)
    sample_point.z = np.round(surface(sample_point.x, sample_point.y), 2)

    # plot the sample point onto graph
    sample_point_plot = plt.plot(sample_point.x, sample_point.y, sample_point.z,
                                 '.',
                                 ms=15,
                                 alpha=1,
                                 color=theme_color,
                                 label=f'Sample Point: ({sample_point.x}, {sample_point.y}, {sample_point.z})',
                                 zorder=1)
    
    x_plot = np.linspace(-plot_range, plot_range, plot_quality)
    y_plot = np.linspace(-plot_range, plot_range, plot_quality)
    
    # create coordinate grid
    X, Y = np.meshgrid(x_plot, y_plot, indexing='ij')
    # get surface Z values 
    Z = surface(X, Y)
    # plot surface in chunks to prioritize contour
    tile_size = 10
    rows,cols = X.shape
    for r in range(0, rows-1, tile_size):
        for c in range(0, cols-1, tile_size):
            r_slice = slice(r, min(r + tile_size + 1, rows))
            c_slice = slice(c, min(c + tile_size + 1, cols))
            
            surface_plot = worker_assigned_axes.plot_surface(X[r_slice, c_slice], Y[r_slice,c_slice], Z[r_slice,c_slice], antialiased=True, cmap=theme_colormap, alpha=1, rstride=1, cstride=1, zorder=1)
            
    # contour plot below surface
    contour = worker_assigned_axes.contour(X, Y, Z, offset=-plot_range, cmap=theme_colormap, zorder=-100)
    contour.computed_zorder = False
    # color bar beside the contour and the surface to show values w.r.t gradient
    cbar = worker_assigned_fig.colorbar(surface_plot, shrink=0.5, aspect=5, pad=0.08)
    cbar.ax.tick_params(labelfontfamily=theme_font_family, labelcolor=theme_font_color)
    
    # calculate partial derivatives
    dSurface_dx = partial_derivative(surface, 0, sample_point)
    dSurface_dy = partial_derivative(surface, 1, sample_point)
    
    # normal point would be given by values of partial derivatives of the surface
    normal_point = Point(-dSurface_dx, -dSurface_dy, 1)
    
    worker_assigned_axes.legend(loc='upper center', 
                                shadow=True, 
                                facecolor='black', 
                                labelcolor=theme_font_color,
                                prop={'family':theme_font_family,
                                      'weight':theme_font_weight,
                                      'size':theme_font_size}
                                )
    
    # arrow to show direction of normal
    worker_assigned_axes.quiver(sample_point.x, sample_point.y, sample_point.z, 
               normal_point.x, normal_point.y, normal_point.z, 
               length=1.2, linewidths=1.65,color=theme_color, alpha=1, zorder=1)

# the task each worker/core has to do
def render_frame_task(frame):
    global worker_assigned_fig, worker_assigned_axes
    
    try:
        # set view orientation
        worker_assigned_axes.view_init(elev=elevation_max * abs(np.sign(frame-   (anim_total_frames/2)) 
                                       if np.sign(frame-(anim_total_frames/2)) != 0 
                                       else 1) * frame/anim_total_frames, 
                                       azim=360*frame*1/anim_total_frames)
        
        
        worker_assigned_fig.savefig(anim_frame_save_path+fr'/frame{frame:04d}.png',dpi=anim_dpi)
        return (frame, True)
    except Exception as e:
        return (frame, False)
  
# -- MAIN EXECUTION -- #
if __name__ == '__main__':
    frame_success = 0
    frame_fail = 0
    print(f'{bcolors.OKBLUE}\n\n---STARTING RENDER---{bcolors.ENDC}')
    print(f'{bcolors.OKCYAN}\nFile Name: {anim_title} {bcolors.ENDC}')
    print(f'{bcolors.OKCYAN}File Extension: {anim_extension} {bcolors.ENDC}')
    print(f'{bcolors.OKCYAN}Frame Rate: {anim_fps}fps {bcolors.ENDC}')
    print(f'{bcolors.OKCYAN}DPI: {anim_dpi} {bcolors.ENDC}')

    print(f'{bcolors.BOLD}\nStarting Elevation: {worker_assigned_axes.elev if worker_assigned_axes!=None else elevation_max}\nStarting Azimuth:{worker_assigned_axes.azim if worker_assigned_axes!=None else 0} {bcolors.ENDC}')
    
    # get core count
    core_count = multiprocessing.cpu_count()
    # assign worker count according to core count
    worker_count = max(1, core_count - 1) if core_count > 4 else core_count    
    
    print(f'{bcolors.BOLD}\n\n---Starting parallel processing on {core_count} cores---{bcolors.ENDC}')
            
    # start timer to time the rendering
    render_time_start = time.time()
    
    # start multiprocess pool
    with multiprocessing.Pool(processes=worker_count, initializer=worker_task) as pool:
        frames = range(1, anim_total_frames+1, 1)
        
        for frame, success in pool.imap_unordered(render_frame_task, frames):
            if success:
                frame_success += 1
                print(f'{bcolors.OKGREEN}Rendered frame {frame}.{bcolors.ENDC}')
            else:
                print(f'{bcolors.FAIL}Error in rendering frame {frame}.{bcolors.ENDC}\nException:{e}\n')
                frame_fail += 1 
    
    
    # end timer once loop/animation complete
    render_time_end = time.time()
    render_time_taken = render_time_end - render_time_start
    print(f'Render complete!\n{bcolors.OKGREEN}Rendered: {frame_success}{bcolors.ENDC}\n{bcolors.FAIL}Failed: {frame_fail}{bcolors.ENDC}')
    print(f'\nTotal time taken to render {frame_success} frames: {render_time_taken} sec')
    
    sequential_renderer.generate_video(anim_frame_save_path, anim_fps, f'{anim_title}.{anim_extension}')

