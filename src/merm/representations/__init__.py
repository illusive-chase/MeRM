from merm.utils.lazy import exports

_GROUPS = {
    'cameras': ['Cameras'], 'images': ['RGBImages', 'NVSMetrics'],
    'meshes': ['Meshes', 'MultiViewMeshes', 'GeometryImages', 'GeometryMetrics', 'PosedGeometryViews'],
    'posed_views': ['PosedViews'], 'metrics': ['BaseMetrics'],
    'slats': ['SLATs', 'MultiViewSLATs'], 'vecset': ['VecSet', 'MultiViewVecSet'],
    'voxels': ['Voxels', 'MultiViewVoxels', 'VoxelMetrics'], 'ovoxels': ['OVoxels', 'MultiViewOVoxels'],
    'isosurface': ['IsoCubes'],
}
__getattr__ = exports(globals(), {name: f'{__name__}.{module}' for module, names in _GROUPS.items() for name in names})
