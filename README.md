# Overseer Bot

[Русский](#ru) · [English](#en)

<a id="ru"></a>
## Русский

Бот проверяет сообщения в Telegram-группах на спам и грубость и учится на решениях администраторов. **По умолчанию он только уведомляет.** Если бот уже работает, переходи к [подключению группы](#ru-group).

### Запуск

1. Получи токен у [@BotFather](https://t.me/BotFather) командой `/newbot`. Запусти Docker Desktop и открой терминал в корне проекта.
2. Если файла `.env` ещё нет, скопируй `.env.example` в `.env`. В PowerShell выполни `Copy-Item .env.example .env`, в Linux или macOS — `cp .env.example .env`.
3. В `.env` задай `BOT_TOKEN`. Для доступа к `/test` и правке словаря укажи свой числовой Telegram ID в `BOT_ADMIN_IDS`. Несколько ID разделяй запятыми. Храни `.env` в секрете.
4. Проверь наличие стартовой модели `models/model.json`. Если её нет, см. [подготовку модели](CLASSIFIER.md#start-model). Без обученных весов бот может пропускать нарушения.

```sh
docker compose up -d --build bot
docker compose logs --tail 50 bot
```

Остановка — `docker compose down`. Для одного токена запускай только один процесс. Если бот работает в Docker, останови его копию в VS Code.

<details>
<summary>Запуск без Docker · Python 3.11+</summary>

Выполни шаги 1–4 без Docker Desktop. Создай окружение командой `python -m venv .venv`. Активируй его через `.\.venv\Scripts\Activate.ps1` в PowerShell или `source .venv/bin/activate` в Linux и macOS.

```sh
python -m pip install -e ".[bot,ocr]"
python -m modbot
```

Для запуска без распознавания эмодзи задай `EMOJI_OCR=0` и установи `python -m pip install -e ".[bot]"`. Остановка — `Ctrl+C`.

</details>

<a id="ru-group"></a>
### Подключение группы

1. Добавь бота в группу, назначь администратором и выдай права удалять сообщения и блокировать участников.
2. Каждому администратору, который хочет получать уведомления, нужно отправить боту **`/start` в личке**.
3. Отправь туда же **`/status`** и выбери группу. Если группа одна, она откроется сразу. Если список пуст, проверь свои права и отправь обычное сообщение в группу.
4. Для проверки ответь в группе на сообщение участника командой `/why`. Бот пришлёт объяснение, а сообщение останется на месте. По умолчанию бот пропускает сообщения администраторов при автоматической проверке.

### Основные команды

| Где | Команда | Что произойдёт |
|---|---|---|
| Личка | `/start` | Подключить уведомления |
| Личка | `/status` или `/settings` | Выбрать группу, проверить права, скачать или загрузить JSON |
| Группа | `/status` или `/settings` | Проверить текущую группу |
| Ответ в группе | `/why` | Объяснить оценку |
| Ответ в группе | `/flag` | Передать сообщение другим администраторам |
| Ответ в группе | `/spam` или `/rude` | Удалить сообщение и обучить бота на выбранной категории |
| Ответ в группе | `/del` или `/ban` | Удалить сообщение. `/ban` также блокирует автора |
| Личка, админ бота | `/test текст` | Проверить текст без действий в группе |

### Настройка модерации

Пороги уведомлений по умолчанию — **70% для спама** и **50% для грубости**. При ошибке нажми «Не нарушение» в уведомлении. Для обучения используй кнопки бота или команды ответа.

- **Одним файлом.** В личке открой `/status` → группу → «Скачать JSON». Измени файл, нажми «Загрузить JSON», отправь его документом и проверь изменения перед подтверждением. `"auto": null` отключает автоматику.
- **Командами в группе.** Чтобы автоматически удалять спам от 90% без бана, сначала отправь `/settings spam action delete`, затем `/settings spam auto 90`. Для отключения отправь `/settings spam auto off`. Порог уведомлений меняется командой `/settings spam alert 70`. Для грубости замени `spam` на `rude`.

**Важно.** Для спама исходное действие — удаление с баном. Проверь действие перед включением автоматики. Отмена может снять бан, но удалённое сообщение восстановить нельзя.

---

<a id="en"></a>
## English

Overseer checks Telegram groups for spam and abusive language and learns from moderator decisions. **It only sends alerts by default.** If the bot is already running, skip to [Connect a group](#en-group).

### Start the bot

1. Send `/newbot` to [@BotFather](https://t.me/BotFather) to get a token. Start Docker Desktop and open a terminal in the project root.
2. If `.env` does not exist, copy `.env.example` to `.env`. Use `Copy-Item .env.example .env` in PowerShell or `cp .env.example .env` on Linux or macOS.
3. Set `BOT_TOKEN` in `.env`. To use `/test` and edit the dictionary, add your numeric Telegram ID to `BOT_ADMIN_IDS`. Separate multiple IDs with commas. Keep `.env` private.
4. Check that `models/model.json` is present. If missing, see [Prepare the model](CLASSIFIER.md#start-model). Without trained weights, the bot may miss violations.

```sh
docker compose up -d --build bot
docker compose logs --tail 50 bot
```

Stop with `docker compose down`. Run only one process per token. If Docker is running the bot, stop any copy running in VS Code.

<details>
<summary>Run without Docker · Python 3.11+</summary>

Complete steps 1–4 without Docker Desktop. Create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux and macOS.

```sh
python -m pip install -e ".[bot,ocr]"
python -m modbot
```

To skip emoji recognition, set `EMOJI_OCR=0` and install `python -m pip install -e ".[bot]"` instead. Stop with `Ctrl+C`.

</details>

<a id="en-group"></a>
### Connect a group

1. Add the bot to the group, promote it to administrator and grant permission to delete messages and ban users.
2. Each group admin who wants alerts should send **`/start` in a private chat** with the bot.
3. Send **`/status`** in the same chat. Select a group if you manage several. If none appear, check your admin rights and send a regular message in the group.
4. Reply to a member’s message with `/why` in the group. The bot explains the score and leaves the message in place. Automatic checks skip admin messages by default.

### Main commands

| Where | Command | Result |
|---|---|---|
| Private chat | `/start` | Enable alerts |
| Private chat | `/status` or `/settings` | Select a group, check permissions, import or export JSON |
| Group | `/status` or `/settings` | Check the current group |
| Group reply | `/why` | Explain the score |
| Group reply | `/flag` | Ask other admins to review the message |
| Group reply | `/spam` or `/rude` | Delete the message and train the bot on the selected category |
| Group reply | `/del` or `/ban` | Delete the message. `/ban` also bans the author |
| Private chat, bot admin | `/test text` | Check text without acting in the group |

### Configure moderation

Default alert thresholds are **70% for spam** and **50% for abuse**. For a false positive, select **Не нарушение** (Not a violation). Use the bot’s buttons or reply commands to provide feedback.

- **One file.** Open `/status` in private, select a group and tap **Скачать JSON** (Download JSON). Edit the file, tap **Загрузить JSON** (Upload JSON), send it as a document and review the changes before confirming. `"auto": null` disables automatic action.
- **Group commands.** To delete spam at 90% or higher without banning the author, send `/settings spam action delete` first, then `/settings spam auto 90`. Disable it with `/settings spam auto off`. Set the alert threshold with `/settings spam alert 70`. For abuse, replace `spam` with `rude`.

**Important.** The default spam action deletes the message and bans its author. Check the action before enabling automation. Undo can lift a ban but cannot restore a deleted message.

---

[Устройство бота / Architecture](ARCHITECTURE.md) · [Модель / Classifier](CLASSIFIER.md) · [Демо / Demo](DEMO.md)
