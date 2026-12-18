"""Access the native modules provided by Blender's embedded Python."""

from importlib import import_module

bpy = import_module("bpy")
bmesh = import_module("bmesh")
mathutils = import_module("mathutils")
Matrix = mathutils.Matrix
Vector = mathutils.Vector
