"""Generate a SYNTHETIC Russian spam dataset for bootstrapping the `spam` category.

Everything here is invented: shop names, @handles, links and phone numbers are
random strings that do not belong to anyone. The ads are deliberately generic
(no prices for specific substances, no instructions, no real contacts).

Output columns: text, label (spam / ok), group (template family). The `group`
column lets the evaluation hold out whole template families, so the test set
is not just paraphrases of training rows.

    python scripts/synth_spam.py --n-spam 3000 --n-ok 3000 --out data/synthetic_spam.csv

Metrics on this data are optimistic by construction: real spam is more
diverse. Use it to bootstrap the bot, then replace it with admin decisions.
"""

from __future__ import annotations

import argparse
import csv
import random
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modbot.classifier.translit import to_translit  # noqa: E402

# --------------------------------------------------------------------------- fake entities
def handle(r: random.Random) -> str:
    stem = r.choice(["lucky", "money", "work", "best", "fast", "pro", "vip", "top", "drop", "cash", "bonus", "shop"])
    return "@" + stem + "_" + "".join(r.choices(string.ascii_lowercase + string.digits, k=r.randint(3, 6)))


def link(r: random.Random) -> str:
    name = "".join(r.choices(string.ascii_lowercase, k=r.randint(5, 9)))
    return r.choice([
        f"https://{name}.{r.choice(['xyz', 'top', 'site', 'online', 'click'])}",
        f"t.me/{name}_{r.randint(10, 99)}",
        f"{name}.{r.choice(['ru', 'com', 'pro'])}/{r.choice(['go', 'bonus', 'start', 'ref'])}",
        f"bit.ly/{''.join(r.choices(string.ascii_letters + string.digits, k=7))}",
    ])


def phone(r: random.Random) -> str:
    return f"+7 9{r.randint(0, 99):02d} {r.randint(0, 999):03d}-{r.randint(0, 99):02d}-{r.randint(0, 99):02d}"


def contact(r: random.Random) -> str:
    return r.choice([handle, link, link, phone])(r)


def money(r: random.Random) -> str:
    v = r.choice([3, 5, 7, 10, 15, 20, 30, 50, 100, 150, 300])
    unit = r.choice(["000 ₽", " тыс.", "к", "$", "%"]) if v < 100 else r.choice(["$", "%", " 000 ₽"])
    return f"{v}{unit}"


EMOJI = ["🔥", "💰", "💸", "🎰", "✅", "⚡", "🚀", "💎", "🤑", "👉", "❗", "🎁", "📈", "🍀"]

# --------------------------------------------------------------------------- spam families
# Each family is a list of sentence pools; a message picks one item from each pool.
# {cash} is money slang, shared by all families.
CASH = ["деньги", "бабки", "бабло", "кэш", "лаве", "реальные деньги", "реальные бабки", "живые деньги", "доллары", "крипту"]
HOOKS = [
    "Только сегодня!", "Не упусти шанс!", "Присоединяйся к нам!", "Мест мало!", "Успей забрать бонус!",
    "Проверено тысячами людей.", "Это не развод!", "Без обмана!", "Жми, пока не удалили!", "Акция до конца недели!",
    "Работаем по всей России.", "Отзывы в профиле.",
]
SPAM: dict[str, list[list[str]]] = {
    "casino": [
        ["Новое онлайн-казино", "Лучшее казино в Европе", "Лучшее казино в интернете", "Слоты с огромными выигрышами",
         "Казино с моментальным выводом", "Игровые автоматы онлайн", "Рулетка и слоты", "Лицензионное казино",
         "Крути слоты и выигрывай", "Джекпот разыгрывается каждый день", "Играй в казино с телефона"],
        ["дарит бонус {money} на первый депозит", "фриспины за регистрацию", "выигрыш выводим за 5 минут",
         "бездепозитный бонус каждому", "выигрывай {cash} каждый день", "сорви джекпот уже сегодня",
         "кэшбэк {money} на проигрыши", "100 фриспинов новичкам", "заработай {cash} с нами"],
        ["Заходи по ссылке {contact}", "Промокод в профиле {contact}", "Регистрация тут: {contact}", "Жми {contact}",
         "Играть: {contact}", "Забирай бонус {contact}"],
    ],
    "betting": [
        ["Договорные матчи", "Прогнозы на спорт с проходимостью 95%", "Ставки без риска", "Слив экспрессов от инсайдера",
         "Ставь на спорт с нами", "Беспроигрышная стратегия ставок", "Точные прогнозы на футбол", "Инсайды из букмекерских контор"],
        ["поднимаем банк за выходные", "приносим {money} в неделю", "гарантия выигрыша", "работаем по инсайдам",
         "заработай {cash} на ставках", "поднимай {cash} каждый день", "плюс {money} к банку"],
        ["Пиши {contact}", "Канал с прогнозами {contact}", "Подробности в лс {contact}", "Вступай {contact}"],
    ],
    "easy_money": [
        ["Заработок без вложений", "Удалённая работа", "Нужны люди на подработку", "Пассивный доход", "Ищу партнёров в команду",
         "Заработай реальные деньги с нами", "Зарабатывай {cash} не выходя из дома", "Лёгкие {cash} для каждого",
         "Подработка для студентов и мам в декрете", "Срочно нужны сотрудники", "Хочешь зарабатывать {cash}?",
         "Работа с телефона", "Простая работа в интернете"],
        ["от {money} в день", "{money} в неделю с телефона", "всего 1-2 часа в день", "без опыта, обучение бесплатно",
         "выплаты каждый день", "доход от {money} в месяц", "платим сразу на карту", "никаких вложений"],
        ["Пиши в лс", "Пишите + в личку", "Подробности {contact}", "Кому интересно, пиши {contact}", "Ставь + и я напишу",
         "Напиши мне слово СТАРТ", "Пиши «хочу» в личку"],
    ],
    "crypto": [
        ["Инвестиции в крипту", "Новый токен перед листингом", "Арбитраж криптовалют", "Трейдинг с наставником",
         "Закрытый крипто-клуб", "Умножь свои {cash} на крипте", "Биткоин-сигналы от профи", "Раздача токенов"],
        ["доход {money} в месяц", "x10 за неделю", "гарантированная прибыль", "без риска, всё под ключ",
         "сигналы с точностью 98%", "заработай {cash} на росте рынка"],
        ["Вход по ссылке {contact}", "Пиши куратору {contact}", "Места ограничены {contact}", "Подключайся {contact}"],
    ],
    "drugs": [
        ["Магазин 24/7", "Качественный стафф", "Закладки по городу", "Лучший товар в регионе", "Тайный магазин",
         "Шишки и кристаллы в наличии", "Работает магазин закладок", "Товар для отдыха"],
        ["доставка в любой район", "работаем без предоплаты", "только проверенный товар", "скидки постоянным клиентам",
         "анонимно и безопасно", "нужны курьеры, оплата {money} в день"],
        ["Бот для заказа {contact}", "Оператор {contact}", "Витрина {contact}", "Заказ через бота {contact}"],
    ],
    "documents": [
        ["Права без экзамена", "Медицинские справки", "Дипломы любых вузов", "Больничный задним числом", "Пропуска и справки",
         "Купить диплом недорого", "Справка для военкомата"],
        ["быстро и недорого", "с внесением в базу", "за 1 день", "оригинальные бланки", "с доставкой"],
        ["Обращайтесь {contact}", "Пишите {contact}", "Звоните {contact}"],
    ],
    "loans": [
        ["Займ без отказа", "Кредит с плохой историей", "Деньги на карту за 5 минут", "Займы без проверок",
         "Нужны {cash} срочно?", "Быстрые {cash} до зарплаты"],
        ["до {money} под 0%", "одобрение 100%", "без справок и поручителей", "первый займ бесплатно"],
        ["Оформить {contact}", "Заявка тут {contact}", "Пиши {contact}"],
    ],
    "accounts": [
        ["Продам аккаунты", "Накрутка подписчиков", "Раскрутка канала", "Продвижение в соцсетях", "Живые подписчики",
         "Накрутка лайков и просмотров", "Продам базу клиентов"],
        ["дешевле всех", "1000 подписчиков за {money}", "гарантия 30 дней", "оптом и в розницу"],
        ["Прайс {contact}", "Пиши {contact}", "Заказ {contact}"],
    ],
}

# --------------------------------------------------------------------------- hard negatives
OK: dict[str, list[str]] = {
    "work_talk": [
        "Кто знает, где сейчас ищут стажёров? Хочу подработку на лето",
        "Мне предложили удалённую работу, но зарплата маленькая",
        "Сколько сейчас платят джунам в Москве?",
        "Устроился на работу, теперь времени на учёбу почти нет",
        "Подскажите, как оформить самозанятость для подработки",
        "У нас на кафедре ищут лаборанта, кому интересно, напишите старосте",
        "Заработок у фрилансеров очень нестабильный, по себе знаю",
        "Наконец-то выплатили стипендию",
    ],
    "money_talk": [
        "Скинемся на подарок преподавателю по 300 рублей?",
        "Кто должен за пиццу, переведите мне по 250",
        "Цены в столовой опять подняли",
        "Курс доллара сегодня опять вырос",
        "Я вложился в облигации, пока доход небольшой",
        "Биткоин опять упал, хорошо что я не покупал",
        "Читал статью про крипту, там всё сложнее, чем кажется",
        "Кредит на машину брать или лучше накопить?",
    ],
    "topic_casino_sport": [
        "Пересматривал вчера «Казино Рояль», хороший фильм",
        "В курсовой разбираю, почему онлайн-казино вызывают зависимость",
        "Кто смотрел матч вчера? Судья ужасный",
        "Ставки на спорт это лотерея, я бы не советовал",
        "Есть статистика по игровой зависимости у студентов?",
        "В новостях писали, что заблокировали очередные казино",
    ],
    "links": [
        "Вот ссылка на запись лекции {link}",
        "Презентация лежит тут {link}",
        "Нашёл хорошую статью по теме курсовой {link}",
        "Расписание обновили, смотрите {link}",
        "Форма для записи на консультацию {link}",
        "Мой репозиторий с лабой, если нужно {link}",
    ],
    "mentions": [
        "{handle} скинь, пожалуйста, задание",
        "{handle} ты сегодня будешь на паре?",
        "Спросите у {handle}, он делал эту лабу",
        "{handle} спасибо, всё получилось",
    ],
    "chat": [
        "Всем привет! Когда следующий семинар?",
        "Дедлайн по курсовой перенесли на пятницу",
        "Кто-нибудь понял третью задачу?",
        "Спасибо за помощь, разобрался",
        "Пишите в лс, если нужна помощь с матаном",
        "Можно перенести встречу на завтра?",
        "Я опоздаю минут на десять",
        "Скиньте фото доски, пожалуйста",
        "Звоните, если что, мой номер есть у старосты",
        "Отличная новость, поздравляю 🎉",
        "Кому нужен конспект, пишите",
        "Всем удачи на экзамене 🍀",
        "Доставка в общежитие опять задерживается",
        "Магазин у корпуса закрыли на ремонт",
        "Справку для деканата можно получить в 214 кабинете",
    ],
}

# --------------------------------------------------------------------------- obfuscation
_LAT = str.maketrans({"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "к": "k"})


# Russian written with look-alike Latin letters, digits and symbol combinations
_MASK = {
    "а": ["a"], "б": ["6"], "в": ["B"], "г": ["r"], "д": ["g"], "е": ["e"], "ж": ["}|{", ">|<"], "з": ["3"],
    "и": ["u"], "й": ["u’", "u`"], "к": ["K", "k"], "л": ["Jl"], "м": ["M"], "н": ["H"], "о": ["o", "0"],
    "п": ["n", "/7"], "р": ["p"], "с": ["c"], "т": ["T"], "у": ["y"], "х": ["x"], "ч": ["4"], "ш": ["w"],
    "щ": ["w"], "ы": ["bl"], "ь": ["b"], "э": ["-)"], "ю": ["l-0"], "я": ["9"],
}


def translit_mask(text: str, r: random.Random) -> str:
    """Write Cyrillic with look-alike symbols: 'проведите' -> '/7poBegute'."""
    out = []
    for ch in text:
        low = ch.lower()
        out.append(r.choice(_MASK[low]) if low in _MASK and r.random() < 0.95 else ch)
    return "".join(out)


def obfuscate(text: str, r: random.Random) -> str:
    words = text.split()
    choice = r.random()
    if choice < 0.2:  # Latin look-alikes inside some words
        words = [w.translate(_LAT) if r.random() < 0.4 else w for w in words]
    elif choice < 0.3:  # letter stretching
        words = [w[: len(w) // 2] + w[len(w) // 2] * 3 + w[len(w) // 2 + 1 :] if len(w) > 4 and r.random() < 0.3 else w for w in words]
    elif choice < 0.38:  # one word spelled with dots
        i = r.randrange(len(words))
        if words[i].isalpha() and len(words[i]) > 3:
            words[i] = ".".join(words[i])
    text = " ".join(words)
    if r.random() < 0.25:
        text = text.upper()
    return text


def decorate(text: str, r: random.Random, emoji_p: float) -> str:
    if r.random() < emoji_p:
        e = "".join(r.choices(EMOJI, k=r.randint(1, 3)))
        text = f"{e} {text}" if r.random() < 0.5 else f"{text} {e}"
    return text


def fill(t: str, r: random.Random) -> str:
    return t.format(money=money(r), contact=contact(r), link=link(r), handle=handle(r), cash=r.choice(CASH))


def make_spam(family: str, r: random.Random) -> str:
    parts = [fill(r.choice(pool), r) for pool in SPAM[family]]
    if r.random() < 0.35:
        parts.insert(r.randint(0, len(parts)), r.choice(HOOKS))
    if r.random() < 0.3:
        parts = parts[:2] if r.random() < 0.5 else [parts[0], parts[-1]]  # short ads too
    sep = r.choice([". ", "! ", "\n", " — ", ", "])
    text = sep.join(parts)
    if r.random() < 0.1:  # a tenth of the spam is fully masked with look-alike symbols
        return decorate(translit_mask(text, r), r, emoji_p=0.55)
    if r.random() < 0.06:  # and some is written in plain Latin transliteration: "Zarabotok bez vlozhenii"
        return decorate(to_translit(text, r), r, emoji_p=0.55)
    return decorate(obfuscate(text, r), r, emoji_p=0.55)


def make_ok(family: str, r: random.Random) -> str:
    text = fill(r.choice(OK[family]), r)
    if r.random() < 0.15:
        text = fill(r.choice(OK["chat"]), r) + " " + text
    return decorate(text, r, emoji_p=0.35)  # real chats use emoji too


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-spam", type=int, default=3000)
    ap.add_argument("--n-ok", type=int, default=3000, help="upper bound; capped by the number of base sentences")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/synthetic_spam.csv")
    args = ap.parse_args()
    r = random.Random(args.seed)
    rows = set()
    while sum(1 for x in rows if x[1] == "spam") < args.n_spam:
        f = r.choice(list(SPAM))
        rows.add((make_spam(f, r), "spam", f"spam:{f}"))
    # Ordinary messages: each base sentence is used at most 15 times, so a few hard negatives
    # ("онлайн-казино вызывают зависимость") do not outweigh the spam vocabulary.
    target = len(rows) + args.n_ok
    used: dict[str, int] = {}
    tries = 0
    while len(rows) < target and tries < args.n_ok * 50:
        tries += 1
        f = r.choice(list(OK))
        base = r.choice(OK[f])
        if used.get(base, 0) >= 15:
            continue
        used[base] = used.get(base, 0) + 1
        text = fill(base, r)
        if r.random() < 0.15:
            text = fill(r.choice(OK["chat"]), r) + " " + text
        if r.random() < 0.06:  # people without a Cyrillic keyboard write ordinary messages in translit too
            text = to_translit(text, r)
        rows.add((decorate(text, r, emoji_p=0.35), "ok", f"ok:{f}"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = sorted(rows)
    r.shuffle(data)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "label", "group"])
        w.writerows(data)
    print(f"{out}: {sum(1 for x in data if x[1] == 'spam')} spam, {sum(1 for x in data if x[1] == 'ok')} ok (synthetic)")


if __name__ == "__main__":
    main()
