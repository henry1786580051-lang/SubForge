"""English to Simplified Chinese for vehicle reviews and US-market GR Corolla names.

Manufacturer spellings, by market and generation:
https://www.toyota.com/content/dam/toyota/brochures/pdf/2026/2026-grcorolla-brochure.pdf
https://pressroom.toyota.com/conquer-every-corner-in-the-2026-toyota-gr-corolla/
https://pressroom.toyota.com/peak-performance-toyota-introduces-the2026-grmn-corolla/
https://pressroom.toyota.com/the-gr-lineup-heats-up-with-new-direct-automatic-transmission-option-on-toyotas-gr-corolla/
https://www.toyota.com.cn/brand/safety/
https://global.toyota/en/newsroom/lexus/41233559.html

Generic ADAS language cross-check:
https://github.com/commaai/openpilot/blob/v0.9.8/selfdrive/ui/translations/main_zh-CHS.ts
"""

from dataclasses import replace

from .terms import Term

ANCHORS = (
    "automotive", "powertrain", "horsepower", "gearbox", "brake pedal", "engine mount",
    "steering wheel", "wheelbase", "all-wheel drive", "ground clearance", "hot hatch",
    "manual transmission", "limited slip differential", "clutch pedal", "GR Corolla",
    "GRMN Corolla", "adaptive dampers", "torque steer", "lane tracing assist",
    "dynamic radar cruise control", "regenerative braking", "brake fade", "shifter throw",
)

TECHNICAL = (
    Term("engine mount", "发动机支座", ("engine mounts",)),
    Term("powertrain", "动力总成"),
    Term("wheelbase", "轴距"),
    Term("ground clearance", "离地间隙"),
    Term("all-wheel drive", "全轮驱动", ("AWD",), "口语可简称四驱"),
    Term("steering wheel", "方向盘"),
    Term("brake pedal", "制动踏板", usage="口语可译刹车踏板"),
    Term("gearbox", "变速箱", ("gearboxes",)),
    Term("manual transmission", "手动变速箱", ("manual gearbox",), "谈驾驶习惯或车型时可说手动挡"),
    Term("limited slip differential", "限滑差速器", ("limited slip differentials", "LSD")),
    Term("Torsen limited slip differential", "托森限滑差速器",
         ("Torsen limited slip differentials", "Torsen LSD"), "保留前轴、后轴等位置"),
    Term("torque split", "扭矩分配比例", usage="按原文标明前后轴或左右轮"),
    Term("mid-range torque", "中段扭矩"),
    Term("torque vectoring", "扭矩矢量控制", usage="按系统和上下文区分左右轮与前后轴；描述 GR-FOUR 模式时可说前后轴扭矩分配"),
    Term("torque steer", "扭矩转向"),
    Term("pound-feet of torque", "磅·英尺的扭矩", ("lb-ft of torque",), "保留原数值和单位"),
    Term("fuel economy", "燃油经济性", usage="车载读数可说油耗；保留 mpg 原值和单位"),
    Term("miles per gallon", "英里/加仑", ("mpg",), "数值越高越省油；以原市场加仑为准"),
    Term("structural rigidity", "车身结构刚性", ("body rigidity",)),
    Term("goop", "车身结构胶", usage="谈车身面板粘接用胶", nearby=("body panels", "structural adhesive")),
    Term("structural adhesive", "车身结构胶", ("structural adhesives",)),
    Term("secondary air intake", "辅助进气口"),
    Term("turbocharged three-cylinder engine", "涡轮增压三缸发动机"),
    Term("boost pressure", "增压压力", ("turbo boost",)),
    Term("hood struts", "发动机盖气撑杆", ("hood strut",)),
    Term("hood prop", "发动机盖支撑杆", ("hood prop rod", "prop rod")),
    Term("forged carbon roof", "锻造碳纤维车顶", ("forged carbon fiber roof",)),
    Term("side skirt", "侧裙", ("side skirts",)),
    Term("rear spoiler", "后扰流板"),
    Term("head-up display", "抬头显示", ("heads-up display", "HUD")),
    Term("seat bolsters", "座椅侧翼", ("side bolsters",)),
    Term("squared setup", "四轮同规格", ("square setup",), "轮胎或轮圈前后同规格"),
    Term("rev counter", "转速表", ("tachometer",)),
    Term("shift knob", "换挡杆球头", ("gear knob",)),
    Term("reverse lockout", "倒挡锁止机构"),
    Term("clutch pedal", "离合器踏板"),
    Term("rev matching", "转速匹配", ("rev match",), "降挡时可说补油；仅在系统代劳时说自动补油"),
    Term("handbrake", "手刹", ("mechanical parking brake",)),
    Term("adaptive dampers", "自适应减振器", ("adaptive damper",)),
    Term("ride quality", "乘坐舒适性", usage="讲路面冲击或悬架滤振时可说乘坐感受"),
    Term("throttle response", "油门响应"),
    Term("half throttle", "半油门"),
    Term("traction control", "牵引力控制"),
    Term("racing line", "赛道走线"),
    Term("adaptive cruise control", "自适应巡航", ("adaptive cruise",), "通用功能名"),
    Term("hill start assist", "坡道起步辅助"),
    Term("lane departure warning", "车道偏离警告", ("lane departure warnings",)),
    Term("center the lane", "让车保持在车道中央", ("lane centering",)),
    Term("blind spot", "盲区", ("blind spots",)),
    Term("wind buffeting", "气流抖振", usage="开窗时可说风灌进来嗡嗡响，按实际描述选词"),
    Term("aftermarket exhaust", "改装排气", ("aftermarket exhausts",)),
    Term("understeer", "转向不足", usage="试驾口语也说推头"),
    Term("oversteer", "转向过度", usage="后轮开始外滑时可说车尾往外甩"),
    Term("body roll", "车身侧倾"),
    Term("damping", "阻尼", usage="悬架减振器的阻尼"),
    Term("unsprung mass", "簧下质量", ("unsprung weight",)),
    Term("brake fade", "制动热衰退"),
    Term("front-wheel drive", "前轮驱动", ("FWD",)),
    Term("rear-wheel drive", "后轮驱动", ("RWD",)),
    Term("final drive ratio", "主减速比"),
    Term("dual-clutch transmission", "双离合变速箱", ("DCT",)),
    Term("turbo lag", "涡轮迟滞"),
    Term("regenerative braking", "制动能量回收", ("regen braking",)),
    Term("one-pedal driving", "单踏板驾驶"),
    Term("parking sensors", "驻车雷达"),
    Term("reverse camera", "倒车影像", ("backup camera",)),
    Term("throttle inputs", "油门操作", usage="讨论线性时可说油门踩多少就给多少"),
    Term("drivetrain hump", "中央传动通道隆起"),
)

# Editorial equivalents for spoken English. Avoid treating casual descriptions as feature names.
DRIVING_EXPRESSIONS = (
    Term("hot hatch", "小钢炮", ("hot hatches", "hot hatchback"), "即高性能两厢车"),
    Term("short-shifting", "提前升挡", ("short-shift", "short-shifted"), "指驾驶动作；短行程换挡机构另译"),
    Term("short shifter", "短行程换挡杆", ("short-throw shifter",)),
    Term("short shift kit", "短行程换挡套件"),
    Term("shifter throw", "换挡杆行程", ("shift throw", "throws on the shifter")),
    Term("bang gears", "快速猛换挡", ("banging gears",)),
    Term("one two shift", "从一挡升到二挡", ("one to two shift",)),
    Term("grab point", "离合器结合点", ("bite point", "clutch engagement point")),
    Term("lugging the engine", "拖挡", ("lugging this engine", "lug the engine"), "高挡低转、发动机吃力"),
    Term("bucking", "前后顿挫", usage="低速行车时车身一窜一顿"),
    Term("crashy", "过坎时冲击生硬", usage="形容悬架滤振"),
    Term("as tested", "按这台试驾车的配置", usage="报价时说这台试驾车的价格"),
    Term("sat behind myself", "坐到按自己身高调好的驾驶座后方"),
    Term("easy to place", "好判断车身位置", usage="驾驶时容易把握车辆在路上或车位里的位置"),
    Term("limo stop", "平稳刹停", ("limo stops",), "可说刹到停稳也不点头"),
    Term("drop a gear", "降一挡", ("drop down a gear", "drop it a gear")),
    Term("wring its neck", "把转速拉高", usage="谈把发动机潜力榨出来"),
    Term("roast the clutch", "烧离合器", ("roast the crap out of your clutch",)),
    Term("pops and burbles", "排气的噼啪声和低沉的咕噜声"),
    Term("long gearing", "每挡覆盖的车速范围大", ("long gears",),
         "谈变速齿比；保留原句否定"),
    Term("gears aren't so long", "每挡覆盖的车速范围不算大"),
    Term("auto brights", "自动远光灯"),
    Term("fake engine noise", "模拟发动机声浪"),
)
TERMS = TECHNICAL + tuple(
    replace(term, usage="试驾口语" + ("。" + term.usage if term.usage else ""))
    for term in DRIVING_EXPRESSIONS
)

TOYOTA_SAFETY_NAMES = (
    Term("Lane Tracing Assist", "智能车道循迹系统", ("LTA",), "丰田中国对 LTA 的正式译名"),
    Term("Dynamic Radar Cruise Control", "动态雷达巡航控制系统", ("DRCC",), "仅在明确点名丰田系统时用"),
)

# Toyota USA 2026 standard and GRMN press kits; Toyota China Safety Sense for LTA/DRCC.
# Preserve US grade/selector names. Chinese explanations here are subtitle glosses.
GR_COROLLA_NAMES = (
    Term("GR Corolla", "GR Corolla", usage="美规车型名"),
    Term("G16E-GTS", "G16E-GTS", usage="发动机代号"),
    Term("Premium Plus", "Premium Plus", usage="美规配置等级，保留英文"),
    Term("Core model", "Core 版", ("Core grade", "Core trim"), "早期美规配置等级，按所述年款"),
    Term("Supersonic Red", "Supersonic Red", usage="美规车漆商品名；可加红色释义"),
    Term("intelligent manual transmission", "iMT 智能手动变速箱", ("iMT",), "保留丰田 iMT 的大小写"),
    Term("GAZOO Racing Direct Automatic Transmission", "DAT 八速自动变速箱",
         ("GR-DAT", "DAT"), "美规简称 DAT"),
    Term("Active Sound Control", "主动声浪控制", ("ASC",), "丰田系统简称 ASC；通过扬声器播放声浪"),
    Term("Gravel mode", "Gravel（砂石）模式", ("into gravel",), "GR-FOUR 前后轴扭矩分配模式"),
    Term("Track mode", "Track（赛道）模式", ("into track",), "本车 GR-FOUR 的模式；按所述年款理解"),
    Term("GR-FOUR Normal", "GR-FOUR 的 Normal（普通）模式", ("GR4 normal",), "四驱分配模式"),
    Term("LBX MORIZO RR", "LBX MORIZO RR", usage="雷克萨斯车型名"),
)
GRMN_MODEL = Term("GRMN Corolla", "GRMN Corolla", ("Grimina GR Corolla",),
                  "丰田美规正式车型名，GRMN 后直接接 Corolla")
GR_FOUR = Term("GR-FOUR", "GR-FOUR", ("GR4",), "丰田四驱系统名；侧裙上的标识也用此拼写")
