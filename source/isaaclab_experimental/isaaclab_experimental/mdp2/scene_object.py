# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Objects of a scene as parts of a task: an entity's config and the uses that come with it."""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from typing import Any

from .config import Entity, TaskCfg


class SceneObject(ABC):
    """An object of the scene, such as a table, a mug, a background, or a light, as a part of a task.

    It brings its scene entity, from :meth:`get_asset_cfg`, and the uses that come with the object, from
    :meth:`get_uses`, such as the reset event of its pose. :func:`~.compose` merges it with the other parts of the
    task, such as ``mdp2.compose(table, mug, background, light, embodiment, task)``, and the environment adds its
    entity to the scene.

    The class keeps no state of its own and defines no constructor, so it mixes into class hierarchies whose
    constructors pass keyword arguments along. Subclasses set :attr:`name`.
    """

    name: str
    """Name of the object's scene entity, by which terms select it, as ``mdp2.Entity(name)``."""

    @property
    def entity(self) -> Entity:
        """The object's scene entity, whose attributes select its fields, as ``obj.entity.root_link_pose_w``."""
        return Entity(self.name)

    @abstractmethod
    def get_asset_cfg(self) -> Any:
        """Return the config of the object's scene entity, such as a ``RigidObjectCfg`` or an ``AssetBaseCfg``."""

    def get_scene_entities(self) -> dict[str, Any]:
        """Return the scene entities that the object brings, by name: its own, and any that it needs beside it, such as
        a ground plane under a background."""
        return {self.name: self.get_asset_cfg()}

    def get_uses(self) -> TaskCfg:
        """Return the uses that come with the object, such as the reset event of its pose, as a partial task config
        without scene entities. None by default."""
        return TaskCfg()

    def to_task_cfg(self) -> TaskCfg:
        """Return the object's scene entities and uses as a partial task config, see :class:`~.TaskPart`."""
        uses = self.get_uses()
        if uses.scene:
            raise ValueError(
                f"get_uses() of '{self.name}' returns scene entities; return them from get_scene_entities()."
            )
        return dataclasses.replace(uses, scene=self.get_scene_entities())


class Object(SceneObject):
    """A scene object from its asset config, such as ``mdp2.Object("mug", RigidObjectCfg(...))``.

    Args:
        name: Name of the object's scene entity, by which terms select it.
        asset_cfg: Config of the object's scene entity, such as a ``RigidObjectCfg`` or an ``AssetBaseCfg``.
        uses: Uses that come with the object, such as the reset event of its pose, as a partial task config without
            scene entities. None for none.
    """

    def __init__(self, name: str, asset_cfg: Any, uses: TaskCfg | None = None) -> None:
        self.name = name
        self.asset_cfg = asset_cfg
        self.uses = uses if uses is not None else TaskCfg()

    def get_asset_cfg(self) -> Any:
        return self.asset_cfg

    def get_uses(self) -> TaskCfg:
        return self.uses


class Background(Object):
    """The static part of a scene, such as a room or a table, from its asset config, and the ground plane under it.

    Args:
        name: Name of the background's scene entity.
        asset_cfg: Config of the background's scene entity, usually an ``AssetBaseCfg``.
        ground: Config of a ground plane that the background brings as the scene entity ``"ground"``. None for none.
        uses: Uses that come with the background, as a partial task config without scene entities. None for none.
    """

    def __init__(self, name: str, asset_cfg: Any, ground: Any | None = None, uses: TaskCfg | None = None) -> None:
        super().__init__(name, asset_cfg, uses)
        self.ground = ground

    def get_scene_entities(self) -> dict[str, Any]:
        entities = super().get_scene_entities()
        if self.ground is not None:
            entities["ground"] = self.ground
        return entities


class Robot(Object):
    """A robot from its articulation config, such as ``mdp2.Robot("robot", FRANKA_ROBOT_CFG)``.

    Tasks select the robot by name, as ``mdp2.Entity("robot")``, so the name must be the one the task uses. ``uses``
    are the uses that come with the robot, such as its actions and observations.
    """
