"""Original synthetic fixture, not BBC content. No download required for smoke testing."""
from pathlib import Path
import csv
from datetime import datetime,timezone
from email.utils import format_datetime
import sys

def generate(path):
    themes=[
        ("Energy",["solar panels","wind turbines","renewable electricity","battery storage","grid capacity","clean power"],["engineers","operators","installers"]),
        ("Football",["football club","striker transfer","league match","goalkeeper save","training pitch","supporters"],["coaches","players","fans"]),
        ("Health",["hospital ward","patient care","medical trial","health research","nursing staff","clinical treatment"],["doctors","nurses","researchers"]),
        ("Technology",["artificial intelligence","machine learning","software model","cloud computing","data systems","robotics"],["developers","scientists","designers"]),
        ("Economy",["inflation rate","interest rates","consumer prices","economic growth","bank lending","retail sales"],["economists","analysts","traders"]),
    ]
    rows=[]
    for t,(theme,phrases,people) in enumerate(themes):
        for i in range(18):
            tag=f"demo-{t}-{i}"
            title=f"{theme}: {phrases[i%6].capitalize()} update {i+1}"
            desc=f"{people[i%3].capitalize()} report on {phrases[i%6]} and {phrases[(i+2)%6]}. A new study examines {phrases[(i+3)%6]}."
            rows.append(dict(title=title,pubDate=format_datetime(datetime(2025,1+i%3,1+i%18,12,tzinfo=timezone.utc)),guid=tag,link=f"https://example.invalid/{tag}",description=desc))
    rows.append(rows[0].copy())
    rows.append(dict(title="",pubDate="bad date",guid="invalid",link="",description=""))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=["title","pubDate","guid","link","description"])
        writer.writeheader();writer.writerows(rows)
    return path

if __name__=="__main__":
    print(generate(sys.argv[1] if len(sys.argv)>1 else "examples/synthetic_news.csv"))
