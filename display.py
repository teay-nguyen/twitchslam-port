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
  MOVE_STEP = 0.25

  def make_mover(self, delta):
    def move(vis, action, mods):
      if action == 0:   # 0 release, 1 press, 2 repeat -- keep moving while held
        return False
      step = self.MOVE_STEP * (4.0 if mods & 1 else 1.0)   # bit 0 is shift
      vis.get_view_control().camera_local_translate(*[d*step for d in delta])
      return True
    return move

  def viewer_init(self, w, h):
    self.state = None
    self.vis = o3d.visualization.VisualizerWithKeyCallback()
    self.vis.create_window(window_name='Map Viewer', width=w, height=h)
    for key, delta in self.MOVE_KEYS.items():
      self.vis.register_key_action_callback(key, self.make_mover(delta))

    opt = self.vis.get_render_option()
    opt.background_color = np.zeros(3)
    opt.point_size = 2.0

    self.pcd = o3d.geometry.PointCloud()
    self.cams = o3d.geometry.LineSet()
    self.vis.add_geometry(self.pcd)
    self.vis.add_geometry(self.cams)
    self.first = True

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
        self.vis.update_geometry(self.pcd)

      if poses.shape[0] != 0:
        cpts, cedges, ccolors = self.cameras_to_lineset(poses)
        self.cams.points = o3d.utility.Vector3dVector(cpts)
        self.cams.lines = o3d.utility.Vector2iVector(cedges)
        self.cams.colors = o3d.utility.Vector3dVector(ccolors)
        self.vis.update_geometry(self.cams)

      # frame the map once, then leave the camera to the user
      if self.first and pts.shape[0] != 0:
        self.vis.reset_view_point(True)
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



