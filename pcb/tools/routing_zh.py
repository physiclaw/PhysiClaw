"""Simplified Chinese labels for the routing viewer and its parts list."""

PROCESSES = {"Wave": "波峰焊", "SMT": "贴片"}

COMPONENTS = {
    "MCU": "微控制器",
    "Inductor": "电感",
    "Crystal": "石英晶体谐振器",
    "Test point": "测试点",
    "Resistor": "电阻",
    "Capacitor": "电容",
    "LED": "发光二极管（LED）",
    "P-channel MOSFET": "P 沟道 MOSFET",
    "USB-to-UART bridge": "USB 转串口芯片",
    "NPN transistor": "NPN 三极管",
    "Transient suppressor": "瞬态电压抑制二极管（TVS）",
    "Reset supervisor": "复位监控芯片",
    "Two-phase stepper motor driver": "两相步进电机驱动芯片",
    "Buck regulator": "降压型开关稳压器",
    "Fuse": "保险丝",
    "JST XH pin header": "JST XH 针座",
    "Zener diode": "稳压二极管",
    "ESP32 Wi-Fi/Bluetooth module": "ESP32 Wi-Fi / 蓝牙模组",
    "Power inductor": "功率电感",
    "Screw terminal block": "螺钉接线端子",
    "DC barrel jack": "直流圆孔电源插座",
    "2-input NAND gate": "双输入与非门",
    "Bus buffer": "总线缓冲器",
    "Schottky diode": "肖特基二极管",
    "ESD protection diode array": "静电保护二极管阵列（ESD）",
    "Tactile switch": "轻触开关",
    "USB-C receptacle": "USB-C 母座",
}

# Keep the same name in the BOM and on the board, even after reannotation.
PART_NAMES = {
    "ESP32-C3-MINI-1-N4": "ESP32-C3 Wi-Fi / 低功耗蓝牙模组",
    "ESP32-C3FH4X": "ESP32-C3 微控制器",
    "ESP32-S3-WROOM-1U-N16R8": "ESP32-S3 Wi-Fi / 低功耗蓝牙模组",
    "FRM121WFR100TM": "电流采样电阻",
    "35ZLH220MEFC8X11.5": "铝电解电容",
}


def component(name: str, mpn: str) -> str:
    return PART_NAMES.get(mpn, COMPONENTS.get(name, name))


# Translate descriptive fields while retaining numeric ratings from the BOM.
SPEC_FIELDS = {
    "integrated PCB antenna": "板载 PCB 天线",
    "4 MB in-package flash": "封装内置 4 MB 闪存",
    "15 pF load": "负载电容 15 pF",
    "40 Ω ESR": "等效串联电阻 40 Ω",
    "100 mΩ DCR": "直流电阻 100 mΩ",
    "±10 ppm initial tolerance": "初始频差 ±10 ppm",
    "Fast-acting": "快断型",
    "−30 V drain–source": "漏源电压 −30 V",
    "≤18.5 mΩ at −4.5 V and 25 °C": "导通电阻 ≤18.5 mΩ（−4.5 V，25 °C）",
    "4 pins": "4 针",
    "2.50 mm pitch": "间距 2.50 mm",
    "Full-speed USB": "全速 USB",
    "4 MB flash": "4 MB 闪存",
    "16 MB flash": "16 MB 闪存",
    "8 MB PSRAM": "8 MB 伪静态内存（PSRAM）",
    "up to 240 MHz": "最高 240 MHz",
    "6 A typical saturation": "饱和电流典型值 6 A",
    "48 mΩ max DCR": "直流电阻最大值 48 mΩ",
    "green": "绿色",
    "red": "红色",
    "blue": "蓝色",
    "40 V collector–emitter": "集电极与发射极间电压 40 V",
    "200 mA collector limit": "集电极最大电流 200 mA",
    "5 mm pitch": "间距 5 mm",
    "2.5 mm center pin": "中心针直径 2.5 mm",
    "13 V standoff": "反向工作电压 13 V",
    "21.5 V max clamp at 28 A (10/1000 µs)": "最大钳位电压 21.5 V（28 A，10/1000 µs）",
    "3-state output": "三态输出",
    "active-low enable": "低电平使能",
    "3 A average": "平均电流 3 A",
    "40 V reverse": "反向电压 40 V",
    "3.08 V falling threshold": "下降阈值 3.08 V",
    "200 ms release delay, typical": "复位释放延时典型值 200 ms",
    "STEP/DIR interface": "STEP/DIR 接口",
    "single-wire UART": "单线 UART",
    "256-microstep interpolation": "支持插值至 256 细分",
    "4 channels": "4 通道",
    "0.5 pF typical per channel": "每通道电容典型值 0.5 pF",
    "4.5–28 V input": "输入 4.5–28 V",
    "400 kHz typical": "典型频率 400 kHz",
    "Momentary, normally open": "常开自复位",
    "aluminum electrolytic": "铝电解",
    "black": "黑色",
    "UART up to 3 Mbps": "UART 速率最高 3 Mbps",
    "external antenna connector": "外接天线接口",
    "2 positions": "2 位",
    "right-angle": "直角型",
    "Schmitt-trigger inputs": "施密特触发输入",
    "5.5 V standoff": "反向工作电压 5.5 V",
    "16 contacts": "16 针",
}


def specification(value: str) -> str:
    return " · ".join(SPEC_FIELDS.get(field, field) for field in value.split(" · "))
