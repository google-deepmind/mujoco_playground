# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Optional visual costumes for Taku. All design coordinates are in mm."""

import math

import mujoco
import numpy as np

OUTFITS = (
    "knight",
    "ranger",
    "sage",
    "florist",
    "medic",
    "scholar",
    "teacher",
    "chef",
    "strategist",
    "scientist",
    "conductor",
    "magician",
    "painter",
    "builder",
    "pilot",
    "star",
)

_PALETTES = (
    ("12594e", "20a981", "bade54"),
    ("075574", "049fb9", "6ee6e0"),
    ("472858", "904b92", "e29bd7"),
    ("854718", "ed9711", "ffdb36"),
)
_GOLD = "ffbf32"
_INK = "222639"
_WHITE = "f5f3ed"
_G = mujoco.mjtGeom


def _rgba(color: str) -> list[float]:
  return [c / 255 for c in bytes.fromhex(color)] + [1.0]


def dress(spec: mujoco.MjSpec, outfit: str) -> None:
  """Dress a fresh, unprefixed Taku spec in place before attaching it."""
  if outfit not in OUTFITS:
    raise ValueError(f"Unknown outfit {outfit!r}. Choose from {OUTFITS}")
  head = spec.body("head_roll_link")
  chest = spec.body("torso_body_link")
  dark, main, trim = _PALETTES[OUTFITS.index(outfit) // 4]
  visual = dict(group=2, mass=0, contype=0, conaffinity=0)

  def shape(
      body: mujoco.MjsBody,
      kind: mujoco.mjtGeom,
      pos: tuple[float, float, float],
      size: tuple[float, float, float],
      color: str,
      tilt: float = 0,
  ) -> None:
    body.add_geom(
        type=kind,
        pos=np.array(pos) / 1000,
        size=np.array(size) / 1000,
        rgba=_rgba(color),
        quat=[math.cos(tilt / 2), math.sin(tilt / 2), 0, 0],
        **visual,
    )

  def panel(
      name: str, points: list[tuple[float, float, float]], color: str
  ) -> None:
    # Give each folded panel a convex hull and a solid back.
    vertices = np.array(points, dtype=float)
    spec.add_mesh(
        name=name,
        uservert=np.vstack([vertices, vertices - [6, 0, 0]]).ravel() / 1000,
    )
    chest.add_geom(
        type=_G.mjGEOM_MESH, meshname=name, rgba=_rgba(color), **visual
    )

  box, oval, disc = _G.mjGEOM_BOX, _G.mjGEOM_ELLIPSOID, _G.mjGEOM_CYLINDER
  cape = outfit in ("knight", "sage", "florist", "strategist", "magician")
  apron = outfit in ("painter", "medic", "chef", "builder")
  for s in (-1, 1):
    side = "left" if s == 1 else "right"
    arm = spec.body(f"{side}_shoulder_roll_link")
    if outfit not in ("painter", "scholar", "pilot"):
      shape(arm, disc, (0, 0, -52), (73, 47, 0), main)
      shape(arm, oval, (0, 0, -6), (73, 73, 62), main)
      shape(arm, disc, (0, 0, -98), (74, 7, 0), trim)
    if outfit == "pilot":
      shape(head, oval, (0, 88 * s, 34), (43, 22, 48), _INK)
      shape(head, oval, (0, 104 * s, 34), (30, 11, 32), _GOLD)
    hem = -105 if cape else -34
    panel(
        f"vest{s}",
        [
            (78, s * 117, 321),
            (133, s * 67, 309),
            (139, s * 21, 68),
            (126, s * 135, hem),
            (66, s * 133, 148),
        ],
        _WHITE if outfit == "scientist" else main,
    )
    panel(
        f"lapel{s}",
        [(121, s * 71, 331), (143, s * 112, 271), (145, s * 24, 105)],
        trim,
    )
    if cape:
      panel(
          f"cape{s}",
          [
              (-85, s * 123, 316),
              (-147, 0, 295),
              (-244, s * 214, -212),
              (-257, 0, -173),
          ],
          dark,
      )
    if outfit in ("teacher", "scholar", "scientist", "pilot", "builder"):
      shade = outfit in ("pilot", "builder")
      if shade:
        shape(head, box, (86, s * 41, 39), (5, 35, 28), _INK)
      for edge in (-1, 1):
        shape(head, box, (87, s * 41, 39 + edge * 27), (5, 36, 4), dark)
        shape(head, box, (87, s * 41 + edge * 33, 39), (5, 4, 27), dark)
      shape(head, box, (87, s * 5, 49), (4, 6, 4), dark)
      shape(head, box, (24, s * 83, 51), (62, 5, 5), dark)
  if apron:
    shape(chest, box, (135, 0, 103), (5, 82, 141), main)
    shape(chest, box, (142, 0, 57), (3, 61, 38), dark)
    shape(chest, box, (146, 0, 91), (2, 62, 4), trim)
  else:
    shape(chest, box, (139, 0, 37), (6, 122, 16), dark)
    shape(chest, box, (147, 0, 37), (4, 23, 13), _GOLD)
  if outfit in ("conductor", "magician", "chef", "star"):
    for s in (-1, 1):
      shape(chest, oval, (137, s * 28, 273), (14, 29, 24), dark, s * 0.25)
    shape(chest, oval, (151, 0, 273), (12, 12, 12), _GOLD)
  elif not apron:
    panel(
        "tie",
        [(139, 0, 299), (140, -19, 210), (140, 0, 178), (140, 19, 210)],
        dark,
    )
    shape(chest, box, (136, 0, 290), (9, 15, 15), trim, 0.785)

  if outfit == "scholar":
    shape(head, disc, (0, 0, 102), (92, 22, 0), dark)
    shape(head, box, (0, 0, 128), (118, 118, 6), dark)
    shape(head, box, (103, -118, 83), (4, 4, 47), _GOLD)
    shape(head, oval, (103, -118, 35), (8, 8, 14), _GOLD)
  elif outfit == "sage":
    shape(head, disc, (0, 0, 90), (157, 6, 0), dark)
    cone = [
        (106 * math.cos(a), 106 * math.sin(a), 92)
        for a in np.arange(12) * math.tau / 12
    ]
    spec.add_mesh(
        name="hat", uservert=np.array(cone + [(-55, 0, 272)]).ravel() / 1000
    )
    head.add_geom(
        type=_G.mjGEOM_MESH, meshname="hat", rgba=_rgba(main), **visual
    )
    shape(head, disc, (0, 0, 104), (102, 9, 0), trim)
  elif outfit in ("ranger", "magician", "strategist"):
    shape(head, disc, (0, 0, 91), (149, 6, 0), dark)
    shape(
        head,
        disc,
        (0, 0, 120),
        (93, 71 if outfit == "magician" else 38, 0),
        main,
    )
    shape(head, disc, (0, 0, 107), (95, 10, 0), trim)
    shape(head, box, (96, 0, 108), (4, 13, 10), _GOLD)
  elif outfit in ("florist", "star", "knight"):
    shape(head, disc, (0, 0, 89), (95, 10, 0), main)
    for i in range(-3, 4):
      a = i * 0.46
      x, y = 93 * math.cos(a), 93 * math.sin(a)
      if outfit == "florist":
        for j in range(5):
          b = j * math.tau / 5
          shape(
              head,
              oval,
              (x, y + 12 * math.cos(b), 94 + 12 * math.sin(b)),
              (9, 9, 9),
              _WHITE,
          )
        shape(head, oval, (x + 7, y, 94), (9, 9, 9), _GOLD)
      else:
        shape(head, box, (x, y, 104 + 10 * (i % 2)), (9, 14, 14), trim, 0.785)
  elif outfit == "chef":
    shape(head, disc, (0, 0, 110), (93, 32, 0), _WHITE)
    for i in range(6):
      a = i * math.tau / 6
      shape(
          head,
          oval,
          (58 * math.cos(a), 58 * math.sin(a), 159),
          (61, 61, 54),
          _WHITE,
      )
  elif outfit in ("painter", "scientist"):
    shape(head, oval, (0, -13, 110), (107, 122, 41), main, 0.22)
    shape(head, oval, (0, -21, 151), (12, 12, 13), dark)
  elif outfit in ("medic", "builder", "pilot"):
    shape(head, oval, (0, 0, 82), (97, 99, 68), main)
    shape(head, oval, (43, 0, 86), (99, 101, 7), trim)
    if outfit == "builder":
      for y in (-28, 0, 28):
        shape(head, oval, (0, y, 103), (82, 8, 53), trim)
    if outfit == "medic":
      for y, z in [(6, 20), (20, 6)]:
        shape(head, box, (95, 0, 112), (5, y, z), _WHITE)
