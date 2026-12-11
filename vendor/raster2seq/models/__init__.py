# ------------------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# ------------------------------------------------------------------------------------

from .raster2seq import build as build_v2
# RoomFormer импортируется только при выборе его архитектуры.


def build_model(args, train=True, tokenizer=None):
    if not args.poly2seq:
        from .roomformer import build
        return build(args, train)
    return build_v2(args, train, tokenizer=tokenizer)
