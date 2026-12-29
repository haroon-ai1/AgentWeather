"""Fixed Urdu wording for the report template and the dashboard assistant (no LLM needed)."""

from __future__ import annotations

import re

DAYS = {"Mon": "پیر", "Tue": "منگل", "Wed": "بدھ", "Thu": "جمعرات", "Fri": "جمعہ", "Sat": "ہفتہ", "Sun": "اتوار"}
CATEGORY = {
    "good": "اچھی", "moderate": "درمیانی", "unhealthy for sensitive groups": "حساس افراد کے لیے مضر",
    "unhealthy": "مضرِ صحت", "very unhealthy": "انتہائی مضرِ صحت", "hazardous": "خطرناک",
}
DIRECTION = {"N": "شمال", "E": "مشرق", "S": "جنوب", "W": "مغرب", "NE": "شمال مشرق", "NW": "شمال مغرب", "SE": "جنوب مشرق", "SW": "جنوب مغرب"}
HAZARD = [  # first match wins
    ("very unhealthy", "انتہائی مضرِ صحت ہوا"), ("hazardous", "خطرناک حد تک آلودہ ہوا"), ("sensitive", "حساس افراد کے لیے مضر ہوا"),
    ("unhealthy", "مضرِ صحت ہوا"), ("extreme heat", "شدید ترین گرمی"), ("heat", "شدید گرمی"), ("frost", "پالا پڑنے کا امکان"),
    ("cold", "سردی کی شدت"), ("urban flooding", "تیز بارش اور پانی جمع ہونے کا خطرہ"), ("flood", "سیلابی ریلے کا خطرہ"), ("rain", "بارش"), ("fog", "دھند"), ("dry", "انتہائی خشک ہوا"),
    ("uv", "تیز دھوپ (یو وی)"), ("gale", "آندھی"), ("wind", "تیز ہوا"),
]
SCRIPT = re.compile(r"[\u0600-\u06ff]")
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٪٫", "01234567890123456789%.")


def is_urdu(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(bool(SCRIPT.match(c)) for c in letters) / len(letters) > 0.6


def plain_digits(text: str) -> str:
    return text.translate(_DIGITS)


def category(name: str) -> str:
    return CATEGORY.get(str(name).lower(), str(name))


def when(short: str) -> str:
    """'Tue 04:00' -> 'منگل 04:00'."""
    day, _, clock = short.partition(" ")
    return f"{DAYS.get(day, day)} {clock}".strip()


def direction(name: str) -> str:
    return DIRECTION.get(name) or DIRECTION.get(name[1:] if len(name) == 3 else name, name)


def hazard(title: str) -> str:
    low = title.lower()
    return next((ur for key, ur in HAZARD if key in low), "موسم کی وارننگ")


def template_report(facts: dict) -> tuple[str, str]:
    t, a, r, h, uv, w = (facts[k] for k in ("temperature", "air_quality", "rain", "humidity", "uv", "wind"))
    city = "اسلام آباد" if facts["city"] == "Islamabad" else facts["city"]
    if facts["alerts"]:
        hazards = list(dict.fromkeys(hazard(x["title"]) for x in facts["alerts"]))
        headline = f"{city}: اگلے 24 گھنٹوں میں {hazards[0]}"
        lead = f"اگلے 24 گھنٹوں کے لیے یہ وارننگ جاری ہے: {'، '.join(hazards)}۔ شہری احتیاط کریں، خاص طور پر بچے، بزرگ اور دمے یا دل کے مریض۔"
    else:
        headline = f"{city}: زیادہ سے زیادہ درجہ حرارت {t['max_c']:.0f} ڈگری"
        lead = f"{city} میں اگلے 24 گھنٹوں کے لیے موسم یا ہوا کی کوئی وارننگ جاری نہیں۔"
    temp = (f"زیادہ سے زیادہ درجہ حرارت {t['max_at']} کے قریب {t['max_c']} ڈگری اور کم سے کم {t['min_at']} کے قریب {t['min_c']} ڈگری رہے گا۔ "
            f"ہوا میں نمی {h['min_pct']} سے {h['max_pct']} فیصد کے درمیان رہے گی۔")
    air = (f"ہوا {a['max_at']} کے قریب سب سے زیادہ آلودہ ہو گی، جب اے کیو آئی {a['max_aqi']} ({category(a['max_category'])}) تک پہنچے گا۔ "
           f"سب سے کم اے کیو آئی {a['min_aqi']} ({category(a['min_category'])}) متوقع ہے۔")
    rain = (f"بارش کا سب سے زیادہ امکان {r['most_likely_at']} کے قریب {r['max_probability_pct']} فیصد ہے۔" if r["max_probability_pct"] >= 30
            else f"بارش کا امکان کم ہے، زیادہ سے زیادہ {r['max_probability_pct']} فیصد۔")
    sky = (f"یو وی انڈیکس {uv['max_at']} کے قریب {uv['max_index']} تک جائے گا۔ ہوا زیادہ تر {direction(w['prevailing_direction'])} سے چلے گی "
           f"اور {w['max_at']} کے قریب رفتار {w['max_speed_kmh']} کلومیٹر فی گھنٹہ تک پہنچے گی۔")
    return headline, "\n\n".join([lead, f"{temp} {air}", f"{rain} {sky}"])


def rule_answer(topic: str, payload: dict) -> str:
    """Urdu version of assistant.rule_answer, from the same hours."""
    hours = [h for h in payload["hours"] if h["aqi"] is not None]
    if not hours:
        return "ابھی کوئی پیش گوئی موجود نہیں۔ براہِ کرم کچھ دیر بعد دوبارہ کوشش کریں۔"
    first, low, high = hours[0], min(hours, key=lambda h: h["aqi"]), max(hours, key=lambda h: h["aqi"])
    if topic == "rain":
        known = [h for h in hours if h["rp"] is not None]
        if not known:
            return "بارش کی پیش گوئی ابھی دستیاب نہیں۔"
        top = max(known, key=lambda h: h["rp"])
        chance = f"سب سے زیادہ امکان {when(top['short'])} کے قریب {round(top['rp'])} فیصد ہے۔"
        if top["rp"] >= 50:
            return f"جی ہاں، بارش متوقع ہے۔ {chance} چھتری ساتھ رکھیں۔"
        return f"بارش ہو سکتی ہے۔ {chance}" if top["rp"] >= 25 else f"اگلے 24 گھنٹوں میں بارش کا امکان کم ہے۔ {chance}"
    if topic == "air":
        return (f"ہوا {when(low['short'])} کے قریب سب سے صاف ہو گی، جب اے کیو آئی {low['aqi']:.0f} ({category(low['cat'])}) ہو گا۔ "
                f"سب سے زیادہ آلودگی {when(high['short'])} کے قریب ہو گی، اے کیو آئی {high['aqi']:.0f} ({category(high['cat'])})۔")
    if topic == "outside":
        v = first["aqi"]
        advice = ("جی ہاں، ہوا باہر جانے کے لیے ٹھیک ہے۔" if v <= 50 else
                  "زیادہ تر لوگوں کے لیے باہر جانا ٹھیک ہے۔ اگر آپ آلودگی سے زیادہ متاثر ہوتے ہیں تو احتیاط کریں۔" if v <= 100 else
                  "مختصر وقت کے لیے باہر جانا ٹھیک ہے۔ بچے، بزرگ اور دمے یا دل کے مریض باہر مشقت سے گریز کریں۔" if v <= 150 else
                  "باہر کم وقت گزاریں، سخت ورزش سے گریز کریں اور این 95 ماسک پہنیں۔ حساس افراد گھر کے اندر رہیں۔" if v <= 200 else
                  "بہتر ہے کہ گھر کے اندر رہیں۔ اگر جانا ضروری ہو تو این 95 ماسک پہنیں اور جلد واپس آئیں۔")
        temp = "" if first["t"] is None else f" اور درجہ حرارت {round(first['t'])} ڈگری"
        return f"{advice} {when(first['short'])} کے لیے اے کیو آئی {v:.0f} ({category(first['cat'])}){temp} متوقع ہے۔"
    temps = [h for h in hours if h["t"] is not None]
    text = ""
    if temps:
        warm, cold = max(temps, key=lambda h: h["t"]), min(temps, key=lambda h: h["t"])
        text = (f"درجہ حرارت {when(warm['short'])} کے قریب {round(warm['t'])} ڈگری تک جائے گا اور {when(cold['short'])} کے قریب "
                f"{round(cold['t'])} ڈگری تک گرے گا۔ ")
    return f"میری پیش گوئی {when(hours[-1]['short'])} تک ہے۔ {text}{rule_answer('air', payload)}"
