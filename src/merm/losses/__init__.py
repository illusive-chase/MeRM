from merm.utils.lazy import exports

__getattr__ = exports(globals(), {
    'GeometryLoss': 'merm.losses.geometry', 'SinkhornOTLoss': 'merm.losses.sinkhorn',
    'ImageLoss': 'merm.losses.image', 'BasicLoss': 'merm.losses.common',
    'ChamferDistance': 'merm.losses.chamfer',
    **{name: 'merm.losses.geometric' for name in ['ChamferDistanceMetric', 'ChamferDistanceFscoreMetric',
        'sample_mesh_surface', 'get_visible_face_mask', 'chamfer_fscore']},
})
