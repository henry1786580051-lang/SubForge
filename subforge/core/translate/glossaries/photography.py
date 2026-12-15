"""English to Simplified Chinese, for spoken camera reviews and tutorials.

English variants checked against ExifTool's EXIF tags, Fujifilm values and zh_cn
catalog. Compact spellings are actual tag names; unit-specific fields retain
their units. Post-processing entries were individually selected from darktable's
English msgids; targets below are subtitle preferences, not a UI catalog import.
https://github.com/exiftool/exiftool/blob/master/lib/Image/ExifTool/Canon.pm
https://github.com/exiftool/exiftool/blob/master/lib/Image/ExifTool/Exif.pm
https://github.com/exiftool/exiftool/blob/master/lib/Image/ExifTool/FujiFilm.pm
https://github.com/exiftool/exiftool/blob/master/lib/Image/ExifTool/Lang/zh_cn.pm
https://github.com/darktable-org/darktable/blob/master/po/zh_CN.po

Matched English and Simplified Chinese X-T5 menus:
https://fujifilm-dsc.com/en/manual/x-t5/menu_shooting/image_quality_setting/
https://fujifilm-dsc.com/zhs/manual/x-t5/menu_shooting/image_quality_setting/
https://fujifilm-dsc.com/zhs/manual/x-t5/menu_shooting/af_mf_setting/
https://fujifilm-dsc.com/zhs/manual/x-t5/taking_photo/bracketing/
Canon AF terminology: https://cam.start.canon/zh/C007/manual/c007.pdf#page=135
X-T6-specific labels and the XF50-140mm II tripod collar are documented by
Fujifilm China in the following product announcements:
https://www.fujifilm.com.cn/cn/zh-hans/news/detail/4107
https://www.fujifilm.com.cn/cn/zh-hans/news/detail/4108
"""

from .terms import Term

ANCHORS = (
    "photography", "fujifilm", "autofocus", "auto focus", "aperture", "shutter speed",
    "film simulation", "lens mount", "mirrorless", "focal length", "image sensor",
    "camera lens", "high ISO", "electronic viewfinder", "depth of field",
    "rolling shutter", "image quality priority", "exposure compensation", "APS-C",
    "EVF", "prime lens", "zoom lens", "telephoto lens", "wide-angle lens", "focus peaking",
    "burst shooting", "tripod mount", "optical viewfinder", "white balance",
    "darktable", "demosaicing", "demosaic", "lens correction", "chromatic aberration",
    "chromatic aberrations", "aperture priority AE", "shutter speed priority AE",
    "area optimal dynamic range", "area optimal D range", "FORTE CHROME",
    "HighISONoiseReduction", "FocalLengthIn35mmFormat", "one-shot AF",
)
# Confirmed transcription variants, enabled only for Fujifilm camera material.
# Product spelling: https://www.fujifilm-x.com/global/products/cameras/x100vi/
FUJIFILM_MODEL = Term("X100VI", "X100VI", ("X106", "X-106"), "富士相机型号，译文保留 X100VI")
FUJIFILM_CAMERA_ANCHORS = (
    "Fuji camera", "Fuji cameras", "Fujifilm camera", "Fujifilm cameras",
    "X-T6", "X-T5", "X-H2S", "X100VI", "X-Trans",
)

STOP_CONTEXT = (
    "exposure", "aperture", "shutter speed", "more light", "less light", "noise reduction",
    "dynamic range", "stabilization", "stabilisation", "underexposed", "overexposed",
)
TERMS = (
    # Exposure, sensor and image quality
    Term("shutter speed", "快门速度", ("ShutterSpeed",)),
    Term("exposure time", "曝光时间", ("ExposureTime",)),
    Term("aperture priority", "光圈优先", ("aperture-priority AE",)),
    Term("shutter priority", "快门优先", ("shutter speed priority AE", "shutter speed priority")),
    Term("aperture", "光圈", usage="仅指镜头通光孔径"),
    Term("exposure compensation", "曝光补偿", ("exposure comp", "ExposureCompensation")),
    Term("exposure compensation dial", "曝光补偿转盘", ("exposure comp dial",)),
    Term("exposure bracketing", "包围曝光"),
    Term("auto exposure bracketing", "自动包围曝光", ("AE bracketing", "AE BKT"),
         "富士 X-T5 菜单作“自动曝光包围”"),
    Term("one and a half stops", "一档半", ("1.5 stops", "a stop and a half"),
         "曝光、动态范围、防抖或等效降噪的档数；保留所修饰的指标", STOP_CONTEXT),
    Term("stops of dynamic range", "档动态范围", ("stop of dynamic range",),
         "保留前面的数量，例如 14 stops of dynamic range 可译“14 档动态范围”"),
    Term("stops of stabilization", "档防抖效果", ("stops of stabilisation",),
         "保留防抖补偿档数"),
    Term("stop down", "收小光圈", ("stopping down", "stopped down"),
         "仅指缩小镜头光圈的操作"),
    Term("f-stop", "光圈值", ("f-stops", "f-number", "f-numbers", "FNumber"),
         "指具体 f 值；表示光圈级差时用“档”"),
    Term("dynamic range", "动态范围", ("DynamicRange",)),
    Term("image sensor", "图像传感器", ("imaging sensor",)),
    Term("full-frame sensor", "全画幅传感器", ("full-frame sensors",)),
    Term("APS-C", "APS-C", usage="保留画幅标记"),
    Term("X-Trans", "X-Trans", usage="保留传感器阵列名称"),
    Term("light gathering", "集光", usage="描述能力可译“集光能力”"),
    Term("high ISO", "高 ISO", usage="口语也可译“高感光度”"),
    Term("native ISO", "原生感光度"),
    Term("spot metering", "点测光"),
    Term("exposure value", "曝光值", usage="保留原文明确给出的 EV 数值和正负号"),
    Term("white balance", "白平衡", ("WhiteBalance",)),
    Term("film simulation", "胶片模拟", ("film simulations",)),
    Term("grain effect", "颗粒效果"),
    Term("color space", "色彩空间", ("colour space", "ColorSpace")),
    Term("color artifacts", "色彩伪影", ("colour artifacts", "colour artefacts", "color artefacts")),
    Term("noise reduction", "降噪", ("NoiseReduction",)),
    Term("high ISO noise reduction", "高 ISO 降噪", ("HighISONoiseReduction", "high ISO NR")),
    Term("long exposure noise reduction", "长时间曝光降噪", ("LongExposureNoiseReduction", "long exposure NR")),
    Term("sharpness", "锐度", usage="指成像锐度时使用"),
    Term("image quality priority", "画质优先", usage="富士 X-T6 高 ISO 降噪选项；普通叙述可译“优先保证画质”"),
    Term("highlight clipping", "高光溢出", usage="口语可译“高光过曝丢失细节”"),
    # X-T6 feature names confirmed by Fujifilm China. The speaker expands D to Dynamic.
    Term("area optimal D range", "区域优化动态范围", ("area optimal dynamic range",)),
    Term("area optimal D range (night)", "区域优化动态范围（夜景）",
         ("area optimal dynamic range (night)",), "仅在原文提到夜景版本时使用"),
    Term("FORTE CHROME", "FORTE CHROME", usage="富士胶片模拟名称，保留拉丁字母"),
    # Lenses, body and handling
    Term("focal length", "焦距", ("focal lengths", "FocalLength")),
    Term("equivalent focal length", "等效焦距"),
    Term("35 mm equivalent focal length", "35 毫米等效焦距",
         ("35mm equivalent focal length", "focal length in 35mm format", "FocalLengthIn35mmFormat")),
    Term("depth of field", "景深", ("DOF",), usage="光学景深；其他领域的自由度另译"),
    Term("prime lens", "定焦镜头", ("prime lenses",)),
    Term("zoom lens", "变焦镜头", ("zoom lenses",)),
    Term("telephoto lens", "长焦镜头", ("telephoto lenses",)),
    Term("wide-angle lens", "广角镜头", ("wide-angle lenses",)),
    Term("lens mount", "镜头卡口", ("lens mounts",)),
    Term("tripod mount", "脚架座",
         usage="按部件选词；富士 XF50-140mm II 镜头评测中指三脚架环，机身底部可指三脚架螺孔"),
    Term("tripod socket", "三脚架螺孔"),
    Term("tripod collar", "三脚架环", ("tripod mount ring",)),
    Term("mount adapter", "卡口转接环", ("mount adapters",)),
    Term("aperture ring", "光圈环"),
    Term("focus ring", "对焦环", ("focusing ring",)),
    Term("crop factor", "裁切系数", ("ScaleFactor35efl", "scale factor to 35 mm equivalent")),
    Term("mirrorless camera", "无反相机", ("mirrorless cameras",)),
    Term("electronic viewfinder", "电子取景器", ("EVF",)),
    Term("optical viewfinder", "光学取景器", ("OVF",)),
    Term("mode dial", "模式转盘"),
    Term("tilting screen", "翻折屏", ("tilt screen",), "按屏幕的实际翻折方向表述"),
    # Autofocus, stabilization, drive modes and video
    Term("autofocus", "自动对焦", ("auto focus", "autofocusing")),
    Term("AF algorithm", "自动对焦算法", ("AF algorithms", "autofocus algorithm", "autofocus algorithms")),
    Term("phase detection autofocus", "相位检测自动对焦", ("phase detect AF", "PDAF")),
    Term("contrast detection autofocus", "反差检测自动对焦", ("contrast detect AF",)),
    Term("manual focus", "手动对焦"),
    Term("out of focus", "失焦", usage="描述拍摄主体时也可译“没对上焦”"),
    Term("continuous autofocus", "连续自动对焦", ("continuous AF", "AF-C")),
    Term("single autofocus", "单次自动对焦", ("single AF", "AF-S", "single-shot autofocus", "One-shot AF"),
         "用于对焦模式；AF-S 作为尼克尔镜头型号前缀时保留原文"),
    Term("eye AF", "眼部自动对焦", ("eye detection AF",)),
    Term("face and eye AF", "人脸和眼部自动对焦"),
    Term("subject detection", "主体检测"),
    Term("auto subject detection", "自动主体检测"),
    Term("subject tracking", "主体追踪"),
    Term("focus point", "对焦点", ("focus points", "AF point", "AF points")),
    Term("focus peaking", "峰值对焦"),
    Term("focus breathing", "对焦呼吸效应", ("lens breathing",)),
    Term("image stabilization", "防抖", ("image stabilisation",)),
    Term("in-body image stabilization", "机身防抖", ("in-body image stabilisation", "IBIS"),
         "IBIS 指机身防抖系统时使用；鸟名 ibis 依物种翻译"),
    Term("optical image stabilization", "光学防抖", ("optical image stabilisation", "OIS")),
    Term("burst shooting", "连拍", ("continuous shooting", "continuous burst", "burst mode")),
    Term("buffer depth", "连拍缓存容量", usage="仅指相机连拍缓存"),
    Term("mechanical shutter", "机械快门"),
    Term("electronic shutter", "电子快门"),
    Term("rolling shutter", "卷帘快门", usage="描述画面变形时可译“果冻效应”"),
    Term("frame rate", "帧率", ("frame rates",)),
    Term("dropped frames", "丢帧", usage="仅指实际缺帧；连拍失焦的画面按失焦表述"),
    Term("street photography", "街头摄影"),
    # RAW development, color and output. Use standalone technical phrases for
    # operations whose short forms also have ordinary conversational senses.
    Term("tone curve", "色调曲线", ("tone curves",)),
    Term("base curve", "基础曲线"),
    Term("local contrast", "局部对比度"),
    Term("tone mapping", "色调映射"),
    Term("saturation", "饱和度", ("color saturation", "colour saturation"),
         "指色彩强度；过曝导致的像素饱和按传感器语境表述"),
    Term("saturated colors", "饱和色彩", ("saturated colours",), usage="口语可译“色彩浓郁”"),
    Term("color calibration", "色彩校准", ("colour calibration",)),
    Term("input color profile", "输入色彩配置文件", ("input colour profile",)),
    Term("output color profile", "输出色彩配置文件", ("output colour profile",)),
    Term("black point compensation", "黑点补偿"),
    Term("soft proof", "软打样", ("softproof", "soft proofing")),
    Term("gamut check", "色域检查"),
    Term("highlight reconstruction", "高光重建", usage="指重建已剪切的高光区域"),
    Term("haze removal", "去雾", ("dehaze",)),
    Term("lens correction", "镜头校正", ("lens corrections",)),
    Term("chromatic aberration", "色差", ("chromatic aberrations",)),
    Term("vignetting", "暗角", usage="镜头边缘变暗或后期暗角效果；技术说明也可译“渐晕”"),
    Term("hot pixels", "热像素", ("hot pixel",)),
    Term("demosaic", "去马赛克", ("demosaicing",),
         "指根据 RAW 的彩色滤镜阵列重建颜色，口语可译“色彩插值”"),
    Term("channel mixer", "通道混合器"),
    Term("sharpening", "锐化", ("image sharpening",),
         "指图像处理操作；成像本身的 sharpness 译“锐度”"),
)
