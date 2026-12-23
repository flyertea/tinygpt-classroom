"""這是自編的組合語料。學生可以改寫詞語，再執行一次本檔案。"""
from pathlib import Path
from itertools import product
from random import Random

names = "小明 小晴 小安 小雨 小文 阿欣 阿朗 阿樂 阿澄 阿俊".split()
weather = {"下雨天": "雨傘", "大晴天": "水壺", "寒冷天": "圍巾", "大風天": "外套"}
places = "公園 海邊 學校 車站 河畔 碼頭".split()
clubs = {
    "圖書館": ["看故事書", "找一本新書", "整理書架", "借書", "查閱資料"],
    "操場": ["跑步", "踢足球", "練習跳遠", "打籃球", "做熱身運動"],
    "音樂室": ["彈鋼琴", "唱歌", "排練合唱", "學習打鼓", "練習吹笛"],
    "電腦室": ["寫程式", "測試網頁", "訓練模型", "製作動畫", "學習打字"],
    "美術室": ["畫水彩畫", "剪紙", "製作海報", "畫一隻貓", "設計書籤"],
    "花園": ["澆花", "觀察蝴蝶", "種向日葵", "記錄氣溫", "拍攝花朵"]
}
def corpus():
    # 特意留起四組「天氣 + 小明出門」，用來測試模型能否處理沒見過的組合。
    rows = []
    for day, who, where, start in product(weather, names, places, ["出門", "上學"]):
        rows.append(f"{day}，{who}{start}前會帶{weather[day]}，再走到{where}。")
    for when, who, where in product(["早上", "午飯後", "放學後", "星期六", "今天"], names, clubs):
        for action in clubs[where]:
            rows.append(f"{when}，{who}在{where}{action}。")
    return rows

def write():
    rows = corpus()
    rng = Random(42)
    rng.shuffle(rows)
    hold = tuple(f"{d}，小明出門" for d in weather)
    # 留起「小明出門」的所有天氣組合，但保留「小明上學」的例子。
    forced = [s for s in rows if s.startswith(hold)]
    pool = [s for s in rows if not s.startswith(hold)]
    n = len(rows)//10 - len(forced)
    for file, lines in [('test.txt',forced),('valid.txt',pool[:n]),('train.txt',pool[n:])]:
        Path(__file__).with_name(file).write_text('\n'.join(lines)+'\n', encoding='utf-8')
if __name__ == "__main__":
    write()
