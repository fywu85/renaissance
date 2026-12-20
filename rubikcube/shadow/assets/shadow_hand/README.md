# Right Shadow Dexterous Hand E3M5

The [MuJoCo Menagerie Shadow Hand](https://github.com/google-deepmind/mujoco_menagerie/tree/main/shadow_hand)
is distributed under [Apache 2.0](LICENSE). Copyright 2022 Shadow Robot Company Ltd.
The XML and three collision meshes come from
[revision c78175e250](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/shadow_hand).
They match upstream modulo whitespace. The simulator removes the references
to display-only meshes before compiling the XML, orients the forearm palm up
and sets the distal contacts in `scene.py`.
