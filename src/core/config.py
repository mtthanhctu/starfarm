DEFAULT_SETTINGS = {
    "language": "en",
    "labels": [
        {
            "name": "crop",
            "desc_en": "Types of crops, agricultural plants, or grains",
            "desc_vi": "Các loại cây trồng, cây nông nghiệp hoặc ngũ cốc"
        },
        {
            "name": "disease",
            "desc_en": "Plant or crop diseases caused by pathogens",
            "desc_vi": "Bệnh hại cây trồng hoặc cây nông nghiệp do tác nhân gây bệnh"
        },
        {
            "name": "pest",
            "desc_en": "Agricultural pests, insects, or rodents affecting crops",
            "desc_vi": "Sâu bệnh, côn trùng hại hoặc động vật gặm nhấm ảnh hưởng đến cây trồng"
        },
        {
            "name": "pesticide",
            "desc_en": "Chemical or biological substances used to destroy pests",
            "desc_vi": "Chất hóa học hoặc sinh học dùng để tiêu diệt sâu hại"
        },
        {
            "name": "fertilizer",
            "desc_en": "Chemical or natural substances added to soil to increase fertility",
            "desc_vi": "Chất hóa học hoặc tự nhiên bổ sung vào đất để tăng độ phì nhiêu"
        },
        {
            "name": "variety",
            "desc_en": "Specific varieties or cultivars of agricultural crops",
            "desc_vi": "Các giống cây trồng hoặc giống cây nông nghiệp cụ thể"
        },
        {
            "name": "symptom",
            "desc_en": "Visible signs of plant diseases or nutrient deficiencies",
            "desc_vi": "Các dấu hiệu nhìn thấy được của bệnh cây hoặc thiếu hụt chất dinh dưỡng"
        },
        {
            "name": "pathogen",
            "desc_en": "Microorganisms like fungi, bacteria, or viruses causing diseases",
            "desc_vi": "Vi sinh vật như nấm, vi khuẩn hoặc vi-rút gây bệnh"
        },
        {
            "name": "season",
            "desc_en": "Agricultural seasons, weather periods, or farming cycles",
            "desc_vi": "Các vụ mùa nông nghiệp, thời kỳ thời tiết hoặc chu kỳ trồng trọt"
        },
        {
            "name": "person",
            "desc_en": "Names of people, individuals, or figures",
            "desc_vi": "Tên người, cá nhân hoặc nhân vật"
        },
        {
            "name": "organization",
            "desc_en": "Names of companies, agencies, institutions, or groups",
            "desc_vi": "Tên công ty, cơ quan, tổ chức hoặc hội nhóm"
        },
        {
            "name": "location",
            "desc_en": "Geographical places, areas, regions, or coordinates",
            "desc_vi": "Địa điểm địa lý, khu vực, vùng miền hoặc tọa độ"
        },
        {
            "name": "date",
            "desc_en": "Dates, years, specific days, or time durations",
            "desc_vi": "Ngày tháng, năm, ngày cụ thể hoặc thời lượng thời gian"
        },
        {
            "name": "quantity",
            "desc_en": "Numerical amounts, measurements, weights, or volumes",
            "desc_vi": "Số lượng bằng số, phép đo, trọng lượng hoặc thể tích"
        }
    ]
}


# Knowledge-graph relationship predicates (global, stored in db.predicates).
# Single source of truth: previously duplicated four times across routes.
DEFAULT_PREDICATES = [
    {
        "name": "cultivated_in",
        "label_en": "is grown in",
        "label_vi": "được trồng ở",
        "desc_en": "Which crop is grown in which region/location",
        "desc_vi": "Cây trồng nào được trồng ở vùng miền/vị trí nào"
    },
    {
        "name": "affected_by",
        "label_en": "is affected by",
        "label_vi": "bị bệnh",
        "desc_en": "Which crop is affected by which disease",
        "desc_vi": "Cây trồng nào bị mắc bệnh hại gì"
    },
    {
        "name": "has_yield",
        "label_en": "has yield",
        "label_vi": "có năng suất",
        "desc_en": "The average or peak yield of a crop",
        "desc_vi": "Năng suất trung bình hoặc tối đa của cây trồng"
    },
    {
        "name": "grown_in_season",
        "label_en": "is grown in season",
        "label_vi": "trồng vào mùa",
        "desc_en": "Which season or time of year the crop is grown",
        "desc_vi": "Mùa vụ gieo trồng của cây trong năm"
    },
    {
        "name": "solution_for",
        "label_en": "is remedy/solution for",
        "label_vi": "giải pháp cho",
        "desc_en": "Remedy or control solution for a crop disease",
        "desc_vi": "Giải pháp phòng trừ hoặc chữa trị cho bệnh hại cây trồng"
    },
]


async def get_predicates(db, seed: bool = True) -> list[dict]:
    """Registered predicates sorted by name; seeds the defaults into an empty collection."""
    import copy
    predicates = await db.predicates.find({}).to_list(length=500)
    if not predicates:
        predicates = copy.deepcopy(DEFAULT_PREDICATES)
        if seed:
            try:
                await db.predicates.insert_many(copy.deepcopy(DEFAULT_PREDICATES))
            except Exception:  # concurrent first request already seeded them
                predicates = await db.predicates.find({}).to_list(length=500) or predicates
    return sorted(predicates, key=lambda x: x["name"])
