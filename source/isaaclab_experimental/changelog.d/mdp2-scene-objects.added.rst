* Added :attr:`~isaaclab_experimental.mdp2.TaskCfg.scene`, the scene entities that a task brings, which
  :class:`~isaaclab_experimental.envs.MDP2Env` adds to its scene, and :class:`~isaaclab_experimental.mdp2.SceneObject`
  and :class:`~isaaclab_experimental.mdp2.TaskPart`, so that :func:`~isaaclab_experimental.mdp2.compose` takes the
  objects of a scene, an embodiment, and a task as parts, such as ``mdp2.compose(table, background, light, robot, task)``.
* Added :class:`~isaaclab_experimental.mdp2.Object`, :class:`~isaaclab_experimental.mdp2.Background`, and
  :class:`~isaaclab_experimental.mdp2.Robot`, scene objects from Isaac Lab asset configs, so that a task is composed
  as ``mdp2.compose(mdp2.Object("cube", cube_cfg), mdp2.Background("table", table_cfg), mdp2.Robot("robot",
  robot_cfg), task)``. A background may bring the ground plane under it.
