# display backends are imported lazily so that `HEADLESS=1 ./slam.py` needs
# neither pygame nor pangolin installed
class Display2D(object):
  def __init__(self, W, H):
    import pygame
    from pygame.locals import DOUBLEBUF
    self.pygame = pygame
    pygame.init()
    self.screen = pygame.display.set_mode((W, H), DOUBLEBUF)
    self.surface = pygame.Surface(self.screen.get_size()).convert()

  def paint(self, img):
    pygame = self.pygame
    # junk
    for event in pygame.event.get():
      pass

    # draw
    #pygame.surfarray.blit_array(self.surface, img.swapaxes(0,1)[:, :, [2,1,0]])

    # RGB, not BGR (might have to switch in twitchslam)
    pygame.surfarray.blit_array(self.surface, img.swapaxes(0,1)[:, :, [0,1,2]])
    self.screen.blit(self.surface, (0,0))

    # blit
    pygame.display.flip()

import multiprocessing
import numpy as np

class Display3D(object):
  def __init__(self):
    self.state = None
    # viewer_thread is a bound method and the Queue is inherited, so this
    # relies on fork; Python 3.14 makes forkserver the Linux default
    ctx = multiprocessing.get_context("fork")
    self.q = ctx.Queue()
    self.vp = ctx.Process(target=self.viewer_thread, args=(self.q,))
    self.vp.daemon = True
    self.vp.start()

  def viewer_thread(self, q):
    global o3d
    from helpers import prefer_x11_backend
    prefer_x11_backend()
    import open3d as o3d
    self.viewer_init(1024, 768)
    while 1:
      self.viewer_refresh(q)

  # a camera frustum, as line segments, in the pose's local frame
  FRUSTUM = np.array([[ 0.0,  0.0,  0.0],
                      [ 0.5,  0.35, 0.7],
                      [ 0.5, -0.35, 0.7],
                      [-0.5, -0.35, 0.7],
                      [-0.5,  0.35, 0.7]])
  FRUSTUM_EDGES = np.array([[0,1],[0,2],[0,3],[0,4],[1,2],[2,3],[3,4],[4,1]])

  # WASD flies the camera, Q/E drop and raise it, hold shift to move faster.
  # camera_local_translate takes (forward, right, up) in the camera's own frame.
  MOVE_KEYS = {ord('W'): ( 1,  0,  0), ord('S'): (-1,  0,  0),
               ord('A'): ( 0, -1,  0), ord('D'): ( 0,  1,  0),
               ord('E'): ( 0,  0,  1), ord('Q'): ( 0,  0, -1)}
  # step is a fraction of the camera trajectory's span, not a fixed distance: the
  # map's own bounding box is useless for scale, since triangulation throws points
  # thousands of units away (a real freiburg run: 32 unit trajectory, 12361 unit
  # point bbox), and a fixed step is invisible at that scale.
  MOVE_STEP_FRAC = 0.02

  def make_mover(self, delta):
    def move(vis, action, mods):
      if action == 0:   # 0 release, 1 press, 2 repeat -- keep moving while held
        return False
      step = self.move_step * (4.0 if mods & 1 else 1.0)   # bit 0 is shift
      self.vc.camera_local_translate(*[d*step for d in delta])
      return True
    return move

  def viewer_init(self, w, h):
    self.state = None
    self.scale = 1.0
    self.move_step = 0.25          # until the first poses arrive
    self.vis = o3d.visualization.VisualizerWithKeyCallback()
    self.vis.create_window(window_name='Map Viewer', width=w, height=h)
    # hold one view control for the viewer's life: get_view_control() hands back
    # a fresh proxy each call, and mixing them corrupts the camera round-trip
    self.vc = self.vis.get_view_control()
    # open3d derives its clipping planes from the point bbox, which the far
    # outliers blow up -- most of the map then falls outside z_near and never
    # renders. Fixed planes, as pangolin's ProjectionMatrix(..., 0.2, 10000) used.
    self.vc.set_constant_z_near(0.2)
    self.vc.set_constant_z_far(10000.0)
    for key, delta in self.MOVE_KEYS.items():
      self.vis.register_key_action_callback(key, self.make_mover(delta))

    opt = self.vis.get_render_option()
    opt.background_color = np.zeros(3)
    opt.point_size = 2.0

    self.pcd = o3d.geometry.PointCloud()
    self.cams = o3d.geometry.LineSet()
    # NOT added yet: add_geometry() on an empty geometry seeds the view control
    # with a degenerate bounding box, and update_geometry() never refreshes it,
    # which leaves every camera computation (including WASD) doing nothing.
    self.first = True

  # Point the camera at the trajectory. reset_view_point() fits open3d's view to
  # the whole point bbox, which the far outliers blow up -- the trajectory then
  # renders about half a pixel wide. set_zoom() is relative to that same bbox, so
  # the extrinsic has to be set directly. Orientation matches the pangolin
  # ModelViewLookAt(0,-10,-8, 0,0,0, 0,-1,0) this replaced: world up is -y.
  def frame_trajectory(self, centres):
    centre = centres.mean(0)
    eye = centre + np.array([0.0, -0.78, -0.62]) * self.scale * 1.5
    z = centre - eye; z /= np.linalg.norm(z)      # open3d camera: +z forward, +y down
    x = np.cross([0.0, 1.0, 0.0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)

    E = np.eye(4)
    E[:3, :3] = np.stack([x, y, z])
    E[:3, 3] = -E[:3, :3] @ eye

    params = self.vc.convert_to_pinhole_camera_parameters()
    params.extrinsic = E
    self.vc.convert_from_pinhole_camera_parameters(params, True)

  # build one LineSet holding every camera, current one in yellow
  def cameras_to_lineset(self, poses):
    pts, edges, colors = [], [], []
    for i, pose in enumerate(poses):
      base = len(pts)
      pts.extend((pose[:3, :3] @ self.FRUSTUM.T).T + pose[:3, 3])
      edges.extend(self.FRUSTUM_EDGES + base)
      colors.extend([[1.0, 1.0, 0.0] if i == len(poses)-1 else [0.0, 1.0, 0.0]] *
                    len(self.FRUSTUM_EDGES))
    return np.array(pts), np.array(edges), np.array(colors)

  def viewer_refresh(self, q):
    while not q.empty():
      self.state = q.get()

    if self.state is not None:
      poses, pts, colors = self.state

      if pts.shape[0] != 0:
        self.pcd.points = o3d.utility.Vector3dVector(pts)
        self.pcd.colors = o3d.utility.Vector3dVector(colors)
        if not self.first:
          self.vis.update_geometry(self.pcd)

      if poses.shape[0] != 0:
        # the trajectory is the only well-conditioned scale in the map
        centres = poses[:, :3, 3]
        span = np.linalg.norm(centres.max(0) - centres.min(0))
        self.scale = max(span, 1.0)          # the first frames span ~0
        self.move_step = self.MOVE_STEP_FRAC * self.scale

        cpts, cedges, ccolors = self.cameras_to_lineset(poses)
        self.cams.points = o3d.utility.Vector3dVector(cpts)
        self.cams.lines = o3d.utility.Vector2iVector(cedges)
        self.cams.colors = o3d.utility.Vector3dVector(ccolors)
        if not self.first:
          self.vis.update_geometry(self.cams)

      # add the geometry once it actually has data, so the view control's
      # bounding box is seeded from real points, then frame the trajectory and
      # leave the camera to the user
      if self.first and poses.shape[0] != 0:
        self.vis.add_geometry(self.pcd)
        self.vis.add_geometry(self.cams)
        self.frame_trajectory(centres)
        self.first = False

    self.vis.poll_events()
    self.vis.update_renderer()

  def paint(self, mapp):
    if self.q is None:
      return

    poses, pts, colors = [], [], []
    for f in mapp.frames:
      # invert pose for display only
      poses.append(np.linalg.inv(f.pose))
    for p in mapp.points:
      pts.append(p.pt)
      colors.append(p.color)
    self.q.put((np.array(poses), np.array(pts), np.array(colors)/256.0))



