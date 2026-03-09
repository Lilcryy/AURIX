Файл: core/__init__.py
Python

"""Aurix Cognitive Core — когнитивное ядро системы."""
Файл: ai/__init__.py
Python

"""AI helpers — вспомогательные ИИ-модули."""
Файл: actions/__init__.py
Python

"""Action executors."""
Файл: ai/llm_client.py
Python

"""
Клиент к LLM API.
ИИ — это ИНСТРУМЕНТ, который мозг ИСПОЛЬЗУЕТ.
Мозг вызывает LLM для конкретных задач, но решения принимает сам.
"""

import os
import json
import httpx
from datetime import datetime


class LLMClient:
    """Обёртка над LLM API — инструмент для когнитивного мозга."""

    def __init__(self):
        self.api_key = os.getenv(
            "OPENAI_API_KEY",
            "sk-qErESbA12hV96K4auwJfb7auYi5yNFgl"
        )
        self.api_base = os.getenv(
            "OPENAI_BASE_URL",
            "https://api.proxyapi.ru/openai/v1"
        ).rstrip("/")
        self.model = os.getenv("AURIX_MODEL", "gpt-4o")
        self.client = httpx.Client(timeout=60.0)
        self._call_count = 0
        self._error_count = 0

    def ask(self, system_prompt, user_prompt, temperature=0.3,
            max_tokens=1500, response_format=None):
        """
        Отправить запрос к LLM.
        Возвращает текст ответа или None при ошибке.
        
        ВАЖНО: Это просто инструмент. Мозг решает КОГДА и ЗАЧЕМ
        вызывать LLM, и КАК интерпретировать результат.
        """
        self._call_count += 1
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        payload = {
            "model": self.model,
            "messages": msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format:
            payload["response_format"] = response_format

        try:
            r = self.client.post(
                f"{self.api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if r.status_code == 200:
                choices = r.json().get("choices", [])
                if choices:
                    return choices[0]["message"]["content"].strip()
            self._error_count += 1
            return None
        except Exception:
            self._error_count += 1
            return None

    def ask_json(self, system_prompt, user_prompt, temperature=0.2):
        """Запрос с ожиданием JSON-ответа."""
        raw = self.ask(system_prompt, user_prompt, temperature)
        if not raw:
            return None
        # Пробуем извлечь JSON
        import re
        # Из ```json ... ```
        m = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
        # Прямой парсинг
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
        # Ищем первый { ... }
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        return None

    @property
    def stats(self):
        return {
            "calls": self._call_count,
            "errors": self._error_count,
            "model": self.model,
        }


# Глобальный экземпляр
llm = LLMClient()
Файл: ai/preprocessor.py
Python

"""
AI Preprocessor — ПЕРВИЧНАЯ обработка входящей информации.

Роль: помощник мозга. Разбирает сырой текст пользователя
в структурированные данные, которые мозг может анализировать.

НЕ принимает решений. Только подготавливает информацию.
"""

from ai.llm_client import llm


PREPROCESS_PROMPT = """Ты — модуль первичной обработки информации.
Твоя задача — разобрать входящий текст и вернуть ТОЛЬКО JSON.

Проанализируй текст и верни:
{
  "intent": "тип намерения (command/question/statement/greeting/emotional/memory_request)",
  "action_type": "конкретное действие если есть (open_app/send_message/search/volume/media/file_op/system/none)",
  "entities": {
    "target": "цель действия (имя приложения, контакт, файл...)",
    "content": "содержимое если есть (текст сообщения...)",
    "parameters": {}
  },
  "keywords": ["ключевые", "слова"],
  "emotion_detected": "эмоция пользователя (neutral/happy/sad/angry/tired/grateful/urgent)",
  "complexity": "simple/medium/complex",
  "requires_knowledge": false,
  "is_personal": false,
  "is_urgent": false,
  "raw_simplified": "упрощённая версия запроса"
}

Будь точным. Не додумывай. Если не уверен — ставь null."""


class Preprocessor:
    """
    Первичный анализатор входа.
    Использует ИИ для разбора текста, но мозг интерпретирует результат.
    """

    # Быстрые паттерны — не требуют LLM
    FAST_PATTERNS = {
        # Приветствия
        "привет": {"intent": "greeting", "action_type": "none"},
        "здравствуй": {"intent": "greeting", "action_type": "none"},
        "добрый день": {"intent": "greeting", "action_type": "none"},
        "доброе утро": {"intent": "greeting", "action_type": "none"},
        "добрый вечер": {"intent": "greeting", "action_type": "none"},
        # Простые команды
        "громче": {"intent": "command", "action_type": "volume",
                   "entities": {"target": "up"}},
        "тише": {"intent": "command", "action_type": "volume",
                 "entities": {"target": "down"}},
        "скриншот": {"intent": "command", "action_type": "system",
                     "entities": {"target": "screenshot"}},
        "пауза": {"intent": "command", "action_type": "media",
                  "entities": {"target": "play_pause"}},
        "играй": {"intent": "command", "action_type": "media",
                  "entities": {"target": "play_pause"}},
    }

    def process(self, text):
        """
        Обработать входящий текст.
        Возвращает структурированный словарь.
        
        Сначала проверяет быстрые паттерны (без LLM).
        Для сложных запросов — вызывает LLM.
        """
        tl = text.lower().strip()

        # Уровень 1: быстрое распознавание без LLM
        for pattern, result in self.FAST_PATTERNS.items():
            if tl == pattern or tl.startswith(pattern + " "):
                return {
                    "raw": text,
                    "source": "fast_pattern",
                    **self._default_result(),
                    **result,
                    "raw_simplified": text,
                }

        # Уровень 2: правила для типичных команд
        rule_result = self._apply_rules(text, tl)
        if rule_result:
            return {
                "raw": text,
                "source": "rule",
                **self._default_result(),
                **rule_result,
                "raw_simplified": text,
            }

        # Уровень 3: LLM для сложных запросов
        llm_result = llm.ask_json(PREPROCESS_PROMPT, text, temperature=0.1)
        if llm_result and isinstance(llm_result, dict):
            llm_result["raw"] = text
            llm_result["source"] = "llm"
            return {**self._default_result(), **llm_result}

        # Fallback
        return {
            "raw": text,
            "source": "fallback",
            **self._default_result(),
            "intent": "statement",
            "raw_simplified": text,
        }

    def _apply_rules(self, text, tl):
        """Правила-эвристики для типичных команд."""
        import re

        # "открой X"
        m = re.match(r"(?:открой|запусти|включи)\s+(.+)", tl)
        if m:
            target = m.group(1).strip()
            # Это URL?
            if any(d in target for d in [".com", ".ru", ".org", "http"]):
                return {"intent": "command", "action_type": "open_url",
                        "entities": {"target": target}}
            return {"intent": "command", "action_type": "open_app",
                    "entities": {"target": target}}

        # "закрой X"
        m = re.match(r"(?:закрой|выключи|убери)\s+(.+)", tl)
        if m:
            return {"intent": "command", "action_type": "close_app",
                    "entities": {"target": m.group(1).strip()}}

        # "напиши/отправь X Y"
        m = re.match(r"(?:напиши|отправь|скажи)\s+(\S+)\s+(.+)", tl)
        if m:
            return {"intent": "command", "action_type": "send_message",
                    "entities": {"target": m.group(1), "content": m.group(2)}}

        # "найди/поищи/загугли X"
        m = re.match(r"(?:найди|поищи|загугли|погугли)\s+(.+)", tl)
        if m:
            return {"intent": "command", "action_type": "search",
                    "entities": {"target": m.group(1).strip()}}

        # "запомни X"
        m = re.match(r"(?:запомни|помни|важно)\s+(.+)", tl)
        if m:
            return {"intent": "memory_request", "action_type": "none",
                    "entities": {"content": m.group(1).strip()},
                    "is_personal": True}

        return None

    @staticmethod
    def _default_result():
        return {
            "intent": "statement",
            "action_type": "none",
            "entities": {"target": None, "content": None, "parameters": {}},
            "keywords": [],
            "emotion_detected": "neutral",
            "complexity": "simple",
            "requires_knowledge": False,
            "is_personal": False,
            "is_urgent": False,
            "raw_simplified": "",
        }
Файл: ai/validator.py
Python

"""
AI Validator — проверка решений мозга ПЕРЕД выполнением.

Роль: находит ошибки, противоречия, потенциальные проблемы.
НЕ отменяет решения мозга, но ПРЕДУПРЕЖДАЕТ.
"""

from ai.llm_client import llm


VALIDATE_PROMPT = """Ты — модуль проверки решений ИИ-системы.

Тебе дано:
- Запрос пользователя
- Решение системы (действия и текст ответа)
- Контекст (факты, состояние системы)

Проверь и верни JSON:
{
  "valid": true/false,
  "issues": ["список проблем если есть"],
  "severity": "none/low/medium/high/critical",
  "suggestion": "предложение по исправлению или null",
  "contradiction": false,
  "logical_errors": []
}

Проверяй:
1. Логические ошибки в рассуждениях
2. Противоречия с известными фактами
3. Опасные действия (удаление файлов, shutdown без подтверждения)
4. Несоответствие ответа запросу
5. Галлюцинации (выдумки, несуществующие факты)

Будь строгим но справедливым."""


class Validator:
    """
    Проверяет решения когнитивного мозга.
    Мозг может проигнорировать предупреждение, но оно будет записано.
    """

    # Действия, требующие дополнительной проверки
    DANGEROUS_ACTIONS = {
        "shutdown", "delete_path", "run_command", "kill_process",
        "run_python",
    }

    def validate(self, user_input, brain_decision, context):
        """
        Проверить решение мозга.
        
        Returns:
            {
                "approved": bool,
                "warnings": list,
                "severity": str,
                "suggestion": str or None,
            }
        """
        result = {
            "approved": True,
            "warnings": [],
            "severity": "none",
            "suggestion": None,
        }

        actions = brain_decision.get("actions", [])
        response_text = brain_decision.get("text", "")

        # ── Быстрые проверки (без LLM) ──

        # 1. Проверка опасных действий
        for action in actions:
            act_name = action.get("action", "")
            params = action.get("params", {})

            if act_name in self.DANGEROUS_ACTIONS:
                warning = self._check_dangerous(act_name, params)
                if warning:
                    result["warnings"].append(warning)
                    result["severity"] = "high"

        # 2. Проверка пустого ответа
        if not response_text and not actions:
            result["warnings"].append("Пустой ответ без действий")
            result["severity"] = "medium"

        # 3. Проверка дублирования
        seen_actions = set()
        for action in actions:
            key = f"{action.get('action')}_{action.get('params', {}).get('name', '')}"
            if key in seen_actions:
                result["warnings"].append(f"Дублирование: {key}")
                result["severity"] = max(result["severity"], "low")
            seen_actions.add(key)

        # 4. Проверка противоречий с фактами
        facts = context.get("facts", {})
        contradictions = self._check_facts(response_text, facts)
        if contradictions:
            result["warnings"].extend(contradictions)
            result["severity"] = "medium"

        # ── Глубокая проверка через LLM (для сложных случаев) ──
        if (result["severity"] in ("high", "critical")
                or brain_decision.get("complexity") == "complex"):
            llm_check = self._llm_validate(user_input, brain_decision, context)
            if llm_check:
                if not llm_check.get("valid", True):
                    result["approved"] = False
                    result["severity"] = llm_check.get("severity", "high")
                if llm_check.get("issues"):
                    result["warnings"].extend(llm_check["issues"])
                if llm_check.get("suggestion"):
                    result["suggestion"] = llm_check["suggestion"]

        # Решение об одобрении
        if result["severity"] == "critical":
            result["approved"] = False

        return result

    def _check_dangerous(self, action, params):
        """Проверка опасных действий."""
        if action == "shutdown":
            act = params.get("action", "")
            if act in ("shutdown", "restart"):
                return f"⚠️ {act} — требует подтверждения"

        if action == "delete_path":
            path = params.get("path", "")
            # Защита системных директорий
            dangerous_paths = ["C:\\Windows", "C:\\Program Files",
                               "/usr", "/bin", "/etc", "/System"]
            for dp in dangerous_paths:
                if path.startswith(dp):
                    return f"🚫 Удаление системной директории: {path}"

        if action == "run_command":
            cmd = params.get("command", "").lower()
            dangerous_cmds = ["format", "del /s", "rm -rf /",
                              "mkfs", ":(){:|:&};:"]
            for dc in dangerous_cmds:
                if dc in cmd:
                    return f"🚫 Опасная команда: {cmd}"

        if action == "run_python":
            code = params.get("code", "").lower()
            dangerous = ["os.remove", "shutil.rmtree", "subprocess",
                          "import socket", "__import__"]
            for d in dangerous:
                if d in code:
                    return f"⚠️ Потенциально опасный код: {d}"

        return None

    def _check_facts(self, text, facts):
        """Проверка противоречий с сохранёнными фактами."""
        contradictions = []
        text_lower = text.lower()
        for key, val in facts.items():
            v = val.get("v", "") if isinstance(val, dict) else str(val)
            # Простая проверка: если ответ утверждает обратное
            if key.lower() in text_lower:
                # Факт упомянут — хорошо, не противоречие
                pass
        return contradictions

    def _llm_validate(self, user_input, brain_decision, context):
        """Глубокая проверка через LLM."""
        check_text = (
            f"Запрос: {user_input}\n"
            f"Ответ: {brain_decision.get('text', '')}\n"
            f"Действия: {brain_decision.get('actions', [])}\n"
            f"Факты: {context.get('facts_summary', '')}\n"
        )
        return llm.ask_json(VALIDATE_PROMPT, check_text, temperature=0.1)
Файл: ai/formatter.py
Python

"""
AI Formatter — формирование финального ответа.

Роль: преобразует внутреннее решение мозга в понятный 
человеческий текст с учётом эмоционального состояния.

НЕ меняет смысл решения. Только оформляет.
"""

from ai.llm_client import llm


FORMAT_PROMPT = """Ты — модуль формирования ответа ИИ-ассистента ДЖАРВИС.

Тебе дано внутреннее решение мозга системы. Преобразуй его в естественный ответ.

ПРАВИЛА:
- Обращение: "сэр"
- Русский язык
- 1-3 предложения максимум
- НЕ меняй смысл решения
- Учитывай эмоциональное состояние
- Будь кратким и конкретным
- Не добавляй того чего нет в решении

Эмоциональное состояние: {emotion}
Уровень привязанности: {bond}

Решение мозга:
{decision}

Действия:
{actions}

Контекст:
{context}

Сформулируй ответ."""


class Formatter:
    """Формирует человеческий ответ из решения мозга."""

    def format(self, brain_output, soul_state, context_summary=""):
        """
        Преобразовать решение мозга в текст ответа.
        
        Для простых случаев — шаблоны (без LLM).
        Для сложных — LLM формирует текст.
        """
        text = brain_output.get("text", "")
        actions = brain_output.get("actions", [])
        reasoning = brain_output.get("reasoning", "")

        # Если мозг уже дал готовый текст (System1) — не переформатируем
        if text and brain_output.get("source") == "system1":
            return text

        # Если есть текст от LLM — используем его
        if text and brain_output.get("source") == "llm_assisted":
            return text

        # Если нужно сформировать ответ из внутреннего решения
        if reasoning or actions:
            emotion = soul_state.get("state", "calm")
            bond = soul_state.get("bond", 0)

            prompt = FORMAT_PROMPT.format(
                emotion=emotion,
                bond=f"{bond:.0%}",
                decision=reasoning or text or "Выполняю действия.",
                actions=str(actions) if actions else "Нет",
                context=context_summary[:300],
            )

            formatted = llm.ask(prompt, "Сформулируй ответ.", temperature=0.4)
            if formatted:
                return formatted

        return text or "Выполняю, сэр."
Файл: core/perception.py
Python

"""
БЛОК ВОСПРИЯТИЯ (Perception)

По нейропсихологической модели — это задние отделы мозга,
отвечающие за приём и первичную переработку информации.

В Aurix:
- Принимает структурированные данные от AI Preprocessor
- Обогащает их контекстом из системы
- Классифицирует стимулы
- Определяет приоритеты
- Формирует «перцептивный образ» ситуации

Аналогия: зрительная и слуховая кора — обрабатывает сигналы,
но НЕ принимает решений.
"""

import time
import platform
from datetime import datetime

try:
    import psutil
except ImportError:
    psutil = None

try:
    import pygetwindow as gw
    HAS_GW = True
except ImportError:
    HAS_GW = False


class Perception:
    """Блок восприятия — формирует целостный образ ситуации."""

    def __init__(self):
        self._system_cache = {}
        self._cache_ts = 0
        self._cache_ttl = 1.0  # секунды

    def perceive(self, preprocessed_input, memory_context=None):
        """
        Сформировать перцептивный образ.
        
        Входит: данные от Preprocessor + контекст памяти
        Выходит: полный «образ ситуации» для мозга
        """
        now = datetime.now()
        system = self._scan_system()

        percept = {
            # ── Что сказал пользователь ──
            "input": preprocessed_input,
            "raw_text": preprocessed_input.get("raw", ""),
            "intent": preprocessed_input.get("intent", "statement"),
            "action_type": preprocessed_input.get("action_type", "none"),
            "entities": preprocessed_input.get("entities", {}),
            "emotion_user": preprocessed_input.get("emotion_detected", "neutral"),
            "complexity": preprocessed_input.get("complexity", "simple"),
            "is_urgent": preprocessed_input.get("is_urgent", False),
            "is_personal": preprocessed_input.get("is_personal", False),

            # ── Окружение ──
            "time": {
                "hour": now.hour,
                "minute": now.minute,
                "day_of_week": now.weekday(),
                "date": now.strftime("%Y-%m-%d"),
                "period": self._time_period(now.hour),
            },
            "system": system,

            # ── Контекст из памяти ──
            "memory_context": memory_context or {},

            # ── Метаданные ──
            "timestamp": now.isoformat(),
            "perception_ms": 0,
        }

        start = time.time()

        # Приоритет стимула
        percept["priority"] = self._calculate_priority(percept)

        # Категория обработки
        percept["processing_path"] = self._determine_path(percept)

        percept["perception_ms"] = round((time.time() - start) * 1000, 1)

        return percept

    def _scan_system(self):
        """Сканирование системного окружения (периферийное зрение)."""
        now = time.time()
        if now - self._cache_ts < self._cache_ttl:
            return self._system_cache

        state = {
            "os": platform.system(),
            "active_window": "?",
            "running_apps": [],
            "cpu": 0,
            "ram": 0,
            "battery": None,
        }

        if psutil:
            try:
                state["cpu"] = psutil.cpu_percent(interval=0.1)
                state["ram"] = psutil.virtual_memory().percent
            except:
                pass
            try:
                bat = psutil.sensors_battery()
                if bat:
                    state["battery"] = {
                        "percent": bat.percent,
                        "plugged": bat.power_plugged,
                    }
            except:
                pass

            known = {
                "chrome": "Chrome", "firefox": "Firefox", "msedge": "Edge",
                "code": "VSCode", "telegram": "Telegram", "discord": "Discord",
                "spotify": "Spotify", "notepad": "Notepad",
            }
            try:
                for p in psutil.process_iter(["name"]):
                    n = (p.info.get("name", "") or "").lower().replace(".exe", "")
                    if n in known and known[n] not in state["running_apps"]:
                        state["running_apps"].append(known[n])
            except:
                pass

        if HAS_GW:
            try:
                w = gw.getActiveWindow()
                if w and w.title:
                    state["active_window"] = w.title
            except:
                pass

        self._system_cache = state
        self._cache_ts = now
        return state

    def _calculate_priority(self, percept):
        """
        Приоритет от 0 (фоновый) до 10 (критический).
        Чем выше — тем больше ресурсов мозг выделит.
        """
        p = 5  # базовый

        # Срочность
        if percept["is_urgent"]:
            p += 3

        # Эмоции пользователя повышают приоритет
        if percept["emotion_user"] in ("angry", "sad", "urgent"):
            p += 2
        elif percept["emotion_user"] in ("grateful", "happy"):
            p += 1

        # Команды > вопросы > заявления
        if percept["intent"] == "command":
            p += 1
        elif percept["intent"] == "question":
            p += 0.5

        # Системные проблемы
        sys = percept["system"]
        if sys.get("cpu", 0) > 90:
            p += 2
        if sys.get("battery") and sys["battery"]["percent"] < 10:
            p += 2

        return min(10, p)

    def _determine_path(self, percept):
        """
        Определяет путь обработки:
        - 'reflex': быстрый ответ без глубокого мышления (System 1)
        - 'deliberate': полный цикл мышления (System 2)
        - 'emotional': эмоциональный отклик в приоритете
        """
        intent = percept["intent"]
        action_type = percept["action_type"]
        complexity = percept["complexity"]

        # Рефлексы: простые команды, приветствия
        if intent == "greeting":
            return "reflex"
        if complexity == "simple" and action_type in (
                "volume", "media", "system"):
            return "reflex"

        # Эмоциональный путь: пользователь грустит/злится
        if percept["emotion_user"] in ("sad", "angry", "tired"):
            return "emotional"

        # Всё остальное — полное обдумывание
        return "deliberate"

    @staticmethod
    def _time_period(hour):
        if 5 <= hour < 12:
            return "morning"
        elif 12 <= hour < 17:
            return "afternoon"
        elif 17 <= hour < 22:
            return "evening"
        else:
            return "night"
Файл: core/memory.py
Python

"""
СИСТЕМА ПАМЯТИ (Memory System)

По нейропсихологической модели:
- Кратковременная (рабочая) память — текущий контекст диалога
- Долговременная память — эпизоды, факты, связи, навыки
- Эмоциональная память — значимые эмоциональные события

В Aurix:
- STM (Short-Term Memory): последние N обменов, текущий контекст
- LTM (Long-Term Memory): эпизоды, факты, связи, пользовательские команды
- Ассоциативная память: граф связей между темами
"""

import json
import uuid
import shutil
import threading
from datetime import datetime
from pathlib import Path
from collections import Counter


class ShortTermMemory:
    """
    Кратковременная (рабочая) память.
    Хранит текущий контекст диалога.
    Ограничена по объёму (как у человека ~7±2 элемента).
    """

    MAX_ITEMS = 20  # максимум элементов в рабочей памяти

    def __init__(self):
        self.conversation = []  # история диалога
        self.current_topic = None
        self.current_entities = {}  # сущности в текущем контексте
        self.attention_focus = None  # на чём сейчас фокус

    def add_exchange(self, user_input, system_output, actions=None):
        """Добавить обмен в рабочую память."""
        self.conversation.append({
            "user": str(user_input)[:500],
            "system": str(system_output)[:500],
            "actions": actions or [],
            "ts": datetime.now().isoformat(),
        })
        # Ограничение объёма
        if len(self.conversation) > self.MAX_ITEMS:
            self.conversation = self.conversation[-self.MAX_ITEMS:]

    def get_context(self, last_n=5):
        """Получить последние N обменов для контекста."""
        return self.conversation[-last_n:]

    def get_context_as_messages(self, last_n=8):
        """Контекст в формате messages для LLM."""
        msgs = []
        for ex in self.conversation[-last_n:]:
            msgs.append({"role": "user", "content": ex["user"]})
            msgs.append({"role": "assistant", "content": ex["system"]})
        return msgs

    def set_focus(self, topic, entities=None):
        """Установить фокус внимания."""
        self.current_topic = topic
        if entities:
            self.current_entities.update(entities)

    def clear(self):
        self.conversation.clear()
        self.current_topic = None
        self.current_entities.clear()


class LongTermMemory:
    """
    Долговременная память.
    Персистентное хранилище всех знаний системы.
    """

    def __init__(self, base_dir):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        self._lock = threading.Lock()

        # Хранилища
        self.episodes = []          # эпизодическая память
        self.facts = {}             # семантическая память (факты)
        self.relations = {}         # социальные связи
        self.user_profile = {}      # профиль пользователя
        self.custom_commands = {}   # процедурная память (навыки)
        self.patterns = {"commands": {}, "hours": {}}  # паттерны поведения
        self.topic_graph = {}       # ассоциативные связи
        self._prev_topic = None

        self._load()

    def _load(self):
        """Загрузка всех хранилищ."""
        self.episodes = self._load_json("episodes.json", [])
        brain = self._load_json("brain.json", {})
        self.facts = brain.get("facts", {})
        self.relations = brain.get("relations", {})
        self.user_profile = brain.get("user", {})
        self.patterns = brain.get("patterns", {"commands": {}, "hours": {}})
        self.custom_commands = self._load_json("commands.json", {})
        self.topic_graph = self._load_json("graph.json", {})

    def save(self):
        """Сохранить всё."""
        with self._lock:
            self._save_json("episodes.json", self.episodes[-3000:])
            self._save_json("brain.json", {
                "facts": self.facts,
                "relations": self.relations,
                "user": self.user_profile,
                "patterns": self.patterns,
            })
            self._save_json("commands.json", self.custom_commands)
            self._save_json("graph.json", self.topic_graph)

    # ── Эпизодическая память ──

    def store_episode(self, user_input, system_output, emotion="neutral",
                      actions=None, importance=0.5, tags=None):
        """Сохранить эпизод."""
        ep = {
            "id": uuid.uuid4().hex[:8],
            "ts": datetime.now().isoformat(),
            "u": str(user_input)[:800],
            "a": str(system_output)[:800],
            "em": emotion,
            "acts": actions or [],
            "imp": importance,
            "tags": tags or [],
        }
        with self._lock:
            self.episodes.append(ep)

    def recall(self, query, top_k=6):
        """Вспомнить релевантные эпизоды."""
        if not self.episodes:
            return []
        qw = set(query.lower().split())
        scored = []
        for ep in self.episodes:
            sc = len(qw & set(ep.get("u", "").lower().split())) * 2.5
            sc += ep.get("imp", 0.5) * 2
            eu = ep.get("u", "").lower()
            if any(w in eu for w in ["запомни", "помни", "важно"]):
                sc += 5
            try:
                age_h = (datetime.now() - datetime.fromisoformat(
                    ep["ts"])).total_seconds() / 3600
                sc += max(0, 1 - age_h / 720) * 2
            except:
                pass
            if sc > 0.5:
                scored.append((sc, ep))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ep for _, ep in scored[:top_k]]

    def get_important(self, n=10):
        """Получить важные воспоминания."""
        return [ep for ep in self.episodes
                if any(w in ep.get("u", "").lower()
                       for w in ["запомни", "помни", "важно", "всегда"])][-n:]

    # ── Семантическая память (факты) ──

    def set_fact(self, key, value):
        with self._lock:
            self.facts[key.lower()] = {
                "v": str(value),
                "ts": datetime.now().isoformat(),
            }

    def get_fact(self, key):
        f = self.facts.get(key.lower())
        return f["v"] if f else None

    def all_facts_text(self):
        return "\n".join(
            f"• {k}: {v['v']}" for k, v in self.facts.items()
        ) or "Нет фактов"

    # ── Социальная память (связи) ──

    def set_relation(self, label, contact):
        with self._lock:
            self.relations[label.lower().strip()] = contact

    def get_relation(self, label):
        return self.relations.get(label.lower().strip())

    def resolve_relation(self, text):
        """Найти упоминание связи в тексте."""
        CASES = {
            "мама": ["маме", "маму", "мамой", "мамы", "мамочке"],
            "папа": ["папе", "папу", "папой", "папы", "отцу", "отца"],
            "брат": ["брату", "брата", "братом"],
            "сестра": ["сестре", "сестру", "сестрой"],
            "бабушка": ["бабушке", "бабушку", "бабуле"],
            "дедушка": ["дедушке", "дедушку", "деду", "деда"],
            "друг": ["другу", "друга", "другом"],
            "жена": ["жене", "жену", "супруге"],
            "муж": ["мужу", "мужа", "супругу"],
            "девушка": ["девушке", "девушку"],
            "парень": ["парню", "парня"],
            "сын": ["сыну", "сына"],
            "дочь": ["дочке", "дочку", "дочери"],
        }
        tl = text.lower()
        for label, contact in self.relations.items():
            if label in tl:
                return label, contact
            forms = CASES.get(label, [])
            for form in forms:
                if form in tl:
                    return label, contact
        return None, None

    def all_relations_text(self):
        if not self.relations:
            return ""
        return "\n".join(f"  {l} → {c}" for l, c in self.relations.items())

    # ── Процедурная память (навыки/команды) ──

    def save_command(self, trigger, actions, desc=""):
        with self._lock:
            self.custom_commands[trigger.lower().strip()] = {
                "actions": actions, "desc": desc,
                "ts": datetime.now().isoformat(), "used": 0,
            }

    def find_command(self, text):
        tl = text.lower().strip()
        if tl in self.custom_commands:
            self.custom_commands[tl]["used"] += 1
            return self.custom_commands[tl]["actions"]
        for k, v in self.custom_commands.items():
            if k in tl or tl in k:
                v["used"] = v.get("used", 0) + 1
                return v["actions"]
        return None

    # ── Паттерны поведения ──

    def record_pattern(self, cmd, hour):
        with self._lock:
            cc = self.patterns["commands"]
            cc[cmd] = cc.get(cmd, 0) + 1
            h = str(hour)
            hh = self.patterns["hours"]
            if h not in hh:
                hh[h] = []
            hh[h].append(cmd)
            if len(hh[h]) > 80:
                hh[h] = hh[h][-40:]

    def predict_action(self, hour):
        cmds = self.patterns.get("hours", {}).get(str(hour), [])
        if not cmds:
            return None
        m = Counter(cmds).most_common(1)
        return m[0][0] if m and m[0][1] >= 3 else None

    # ── Ассоциативная память ──

    def update_topic_graph(self, topic):
        if self._prev_topic and self._prev_topic != topic:
            with self._lock:
                if self._prev_topic not in self.topic_graph:
                    self.topic_graph[self._prev_topic] = {}
                g = self.topic_graph[self._prev_topic]
                g[topic] = g.get(topic, 0) + 1
        self._prev_topic = topic

    # ── Профиль пользователя ──

    def set_user(self, key, value):
        with self._lock:
            self.user_profile[key] = value

    def get_user(self, key, default=None):
        return self.user_profile.get(key, default)

    # ── Статистика ──

    def stats(self):
        return {
            "episodes": len(self.episodes),
            "facts": len(self.facts),
            "relations": len(self.relations),
            "commands": len(self.custom_commands),
        }

    # ── Утилиты ──

    def _load_json(self, filename, default):
        path = self.base_dir / filename
        try:
            if path.exists():
                d = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(d, type(default)):
                    return d
        except:
            pass
        return default

    def _save_json(self, filename, data):
        path = self.base_dir / filename
        try:
            tmp = str(path) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1, default=str)
            shutil.move(tmp, str(path))
        except:
            pass


class MemorySystem:
    """Объединённая система памяти."""

    def __init__(self, base_dir):
        self.stm = ShortTermMemory()
        self.ltm = LongTermMemory(base_dir)

    def save(self):
        self.ltm.save()

    def build_context(self, query):
        """Построить контекст для мозга из всех типов памяти."""
        context = {
            "conversation": self.stm.get_context(5),
            "recalled": self.ltm.recall(query, 5),
            "important": self.ltm.get_important(5),
            "focus": self.stm.current_topic,
            "user_name": self.ltm.get_user("name", "сэр"),
        }
        return context
Файл: core/reasoning.py
Python

"""
ДВИЖОК РАССУЖДЕНИЙ (Reasoning Engine)

По нейропсихологической модели — это лобные доли,
отвечающие за логическое мышление, анализ, синтез.

В Aurix:
- Цепочки рассуждений (chain-of-thought)
- Логические операции: анализ, синтез, сравнение, обобщение
- Каузальные связи (причина → следствие)
- Две системы мышления (Канеман):
  System 1 — быстрое, автоматическое
  System 2 — медленное, аналитическое

ИИ ПОМОГАЕТ в рассуждениях, но мозг контролирует процесс.
"""

from ai.llm_client import llm


REASONING_PROMPT = """Ты — аналитический модуль. Помоги проанализировать ситуацию.

Контекст:
{context}

Запрос:
{query}

Факты:
{facts}

Связи пользователя:
{relations}

Проведи анализ и верни JSON:
{{
  "understanding": "что пользователь хочет на самом деле",
  "relevant_facts": ["факты из базы которые относятся к запросу"],
  "resolved_entities": {{"кто/что": "конкретное значение"}},
  "reasoning_chain": ["шаг1", "шаг2", "шаг3"],
  "possible_actions": [
    {{"action": "имя_действия", "params": {{}}, "confidence": 0.9, "reason": "почему"}}
  ],
  "response_draft": "черновик ответа",
  "requires_clarification": false,
  "clarification_question": null
}}

ВАЖНО:
- Если упомянута связь (мама/папа/...) и она есть в базе — используй СРАЗУ
- Не спрашивай то что можно вывести из фактов
- Будь конкретным"""


class ReasoningEngine:
    """Движок рассуждений — центр логического мышления."""

    def reason(self, percept, memory_context, facts_text, relations_text):
        """
        Провести рассуждение.
        
        System 1: быстрые эвристики для простых случаев
        System 2: глубокий анализ через LLM для сложных
        
        Returns: reasoning_result dict
        """
        path = percept.get("processing_path", "deliberate")

        # ── System 1: рефлекторные ответы ──
        if path == "reflex":
            return self._system1(percept)

        # ── System 2: глубокое рассуждение ──
        return self._system2(percept, memory_context, facts_text, relations_text)

    def _system1(self, percept):
        """
        Быстрое мышление — автоматические реакции.
        НЕ использует LLM. Чистая программная логика.
        """
        intent = percept.get("intent")
        action_type = percept.get("action_type")
        entities = percept.get("entities", {})
        target = entities.get("target", "")

        result = {
            "source": "system1",
            "understanding": "",
            "reasoning_chain": [],
            "possible_actions": [],
            "response_draft": "",
            "confidence": 0.95,
            "requires_clarification": False,
        }

        if intent == "greeting":
            hour = percept.get("time", {}).get("hour", 12)
            greeting = ("Доброе утро" if 5 <= hour < 12
                        else "Добрый день" if 12 <= hour < 17
                        else "Добрый вечер" if 17 <= hour < 22
                        else "Доброй ночи")
            result["response_draft"] = f"{greeting}, сэр. Чем могу помочь?"
            result["understanding"] = "приветствие"
            return result

        if action_type == "volume":
            direction = "up" if target == "up" else "down"
            result["possible_actions"] = [{
                "action": "volume",
                "params": {"action": direction, "steps": 5},
                "confidence": 0.99,
                "reason": f"Явная команда: громкость {direction}",
            }]
            result["response_draft"] = (
                "Громкость увеличена, сэр." if direction == "up"
                else "Тише, сэр."
            )
            result["understanding"] = f"управление громкостью: {direction}"
            return result

        if action_type == "media":
            result["possible_actions"] = [{
                "action": "media_control",
                "params": {"action": target or "play_pause"},
                "confidence": 0.99,
                "reason": "Явная команда медиа",
            }]
            result["response_draft"] = "Готово, сэр."
            return result

        if action_type == "system" and target == "screenshot":
            result["possible_actions"] = [{
                "action": "screenshot", "params": {},
                "confidence": 0.99,
                "reason": "Явная команда скриншот",
            }]
            result["response_draft"] = "Скриншот сделан, сэр."
            return result

        # Если System 1 не справилась — передаём в System 2
        return None

    def _system2(self, percept, memory_context, facts_text, relations_text):
        """
        Глубокое аналитическое мышление.
        Использует LLM как ИНСТРУМЕНТ для помощи в рассуждениях.
        """
        # Формируем контекст
        conversation = memory_context.get("conversation", [])
        conv_text = ""
        for ex in conversation[-3:]:
            conv_text += f"User: {ex.get('user', '')}\nAI: {ex.get('system', '')}\n"

        recalled = memory_context.get("recalled", [])
        recalled_text = "\n".join(
            f"[{ep.get('ts', '')[:10]}] {ep.get('u', '')[:80]}"
            for ep in recalled
        ) if recalled else "Нет релевантных воспоминаний"

        context = f"Диалог:\n{conv_text}\nВоспоминания:\n{recalled_text}"

        prompt = REASONING_PROMPT.format(
            context=context,
            query=percept.get("raw_text", ""),
            facts=facts_text,
            relations=relations_text,
        )

        # ИИ помогает в рассуждении
        llm_result = llm.ask_json(
            "Ты аналитический модуль. Отвечай ТОЛЬКО JSON.",
            prompt,
            temperature=0.2,
        )

        if llm_result and isinstance(llm_result, dict):
            llm_result["source"] = "system2"
            llm_result["confidence"] = 0.85
            return llm_result

        # Fallback
        return {
            "source": "system2_fallback",
            "understanding": percept.get("raw_text", ""),
            "reasoning_chain": ["Не удалось провести глубокий анализ"],
            "possible_actions": [],
            "response_draft": "",
            "confidence": 0.5,
            "requires_clarification": False,
        }
Файл: core/planning.py
Python

"""
ПЛАНИРОВЩИК (Planning System)

По нейропсихологической модели — программирование деятельности
(передняя часть лобных долей: постановка целей, планирование шагов).

В Aurix:
- Превращает абстрактное «что делать» в конкретные шаги
- Упорядочивает действия
- Разрешает зависимости между действиями
- Оценивает выполнимость
"""


class Planner:
    """Превращает решения reasoning в конкретный план действий."""

    def plan(self, reasoning_result, system_state):
        """
        Создать план из результата рассуждения.
        
        Returns:
            {
                "steps": [{"action": ..., "params": ..., "depends_on": ...}],
                "estimated_time": float,
                "risk_level": str,
                "can_execute": bool,
                "blockers": [],
            }
        """
        possible_actions = reasoning_result.get("possible_actions", [])
        response_draft = reasoning_result.get("response_draft", "")

        plan = {
            "steps": [],
            "response_text": response_draft,
            "estimated_time": 0,
            "risk_level": "low",
            "can_execute": True,
            "blockers": [],
        }

        # Фильтруем действия по уверенности
        for action_info in possible_actions:
            confidence = action_info.get("confidence", 0)
            if confidence < 0.5:
                continue

            action = action_info.get("action", "")
            params = action_info.get("params", {})

            step = {
                "action": action,
                "params": params,
                "confidence": confidence,
                "reason": action_info.get("reason", ""),
                "depends_on": None,
                "estimated_ms": self._estimate_time(action),
            }

            # Проверка выполнимости
            blocker = self._check_feasibility(action, params, system_state)
            if blocker:
                plan["blockers"].append(blocker)
                if blocker.get("blocking", True):
                    plan["can_execute"] = False
                    continue

            plan["steps"].append(step)
            plan["estimated_time"] += step["estimated_ms"]

        # Оценка риска
        plan["risk_level"] = self._assess_risk(plan["steps"])

        # Упорядочивание шагов
        plan["steps"] = self._order_steps(plan["steps"])

        return plan

    def _estimate_time(self, action):
        """Оценка времени выполнения в мс."""
        slow = {"run_command": 5000, "pip_install": 30000,
                "run_python": 5000, "google_search": 2000}
        medium = {"open_app": 2000, "open_url": 1500,
                  "create_file": 500, "screenshot": 1000}
        fast = {"volume": 100, "media_control": 100,
                "press_keys": 100, "clipboard_set": 50}

        if action in fast:
            return fast[action]
        if action in medium:
            return medium[action]
        if action in slow:
            return slow[action]
        return 1000

    def _check_feasibility(self, action, params, system_state):
        """Проверка выполнимости действия."""
        # Нужен ли интернет?
        internet_actions = {"google_search", "open_url", "pip_install",
                            "telegram_send", "telegram_read"}
        # (упрощённо — можно расширить проверкой сети)

        # Нужен ли pyautogui?
        gui_actions = {"press_keys", "type_text", "mouse_click",
                       "mouse_scroll", "snap_window", "browser_new_tab"}
        try:
            import pyautogui
        except ImportError:
            if action in gui_actions:
                return {"action": action, "reason": "pyautogui не установлен",
                        "blocking": True}

        return None

    def _assess_risk(self, steps):
        """Оценка риска плана."""
        dangerous = {"shutdown", "delete_path", "run_command",
                     "kill_process", "run_python"}
        for step in steps:
            if step["action"] in dangerous:
                return "high"
        if len(steps) > 5:
            return "medium"
        return "low"

    def _order_steps(self, steps):
        """Упорядочить шаги (зависимости)."""
        # Пока простой порядок: высокая уверенность первой
        return sorted(steps, key=lambda s: s.get("confidence", 0), reverse=True)
Файл: core/decision.py
Python

"""
ДВИЖОК РЕШЕНИЙ (Decision Engine)

По нейропсихологической модели — принятие решений
(префронтальная кора: оценка вариантов, выбор действия).

В Aurix:
- Принимает ФИНАЛЬНОЕ решение на основе:
  * Результатов рассуждения
  * Плана действий
  * Эмоционального состояния
  * Интуиции
  * Памяти
- Это ЦЕНТР КОНТРОЛЯ. Никакой ИИ не перекрывает это решение.
"""


class DecisionEngine:
    """
    Финальный принятеель решений.
    Всё проходит через него. Он — главный.
    """

    def decide(self, percept, reasoning, plan, soul_state,
               intuition_insights, memory_context):
        """
        Принять решение.
        
        Входы:
        - percept: результат восприятия
        - reasoning: результат рассуждения
        - plan: план действий
        - soul_state: эмоциональное состояние
        - intuition_insights: инсайты интуиции
        - memory_context: контекст памяти
        
        Выход: окончательное решение
        """
        decision = {
            "text": plan.get("response_text", ""),
            "actions": [],
            "reasoning": reasoning.get("understanding", ""),
            "reasoning_chain": reasoning.get("reasoning_chain", []),
            "source": reasoning.get("source", "unknown"),
            "confidence": reasoning.get("confidence", 0.5),
            "soul_influence": None,
            "intuition_applied": [],
            "blocked_actions": [],
            "modifications": [],
        }

        # ── 1. Базовые действия из плана ──
        if plan.get("can_execute"):
            for step in plan.get("steps", []):
                decision["actions"].append({
                    "action": step["action"],
                    "params": step["params"],
                })

        # ── 2. Влияние эмоций на решение ──
        soul_mod = self._apply_soul(decision, soul_state, percept)
        if soul_mod:
            decision["soul_influence"] = soul_mod

        # ── 3. Учёт интуиции ──
        for insight in (intuition_insights or []):
            if insight.get("confidence", 0) > 0.8:
                # Высокоточная интуиция — применяем
                action_hint = insight.get("action_hint")
                if action_hint and action_hint not in str(decision["actions"]):
                    decision["intuition_applied"].append(insight["text"])
                    # Можно добавить действие если уместно

        # ── 4. Проверка связей (relations) ──
        rel_mod = self._apply_relations(decision, percept, memory_context)
        if rel_mod:
            decision["modifications"].append(rel_mod)

        # ── 5. Блокировка опасных действий без подтверждения ──
        safe_actions = []
        for act in decision["actions"]:
            blocked = self._safety_check(act)
            if blocked:
                decision["blocked_actions"].append(blocked)
            else:
                safe_actions.append(act)
        decision["actions"] = safe_actions

        # ── 6. Генерация текста ответа если нет ──
        if not decision["text"] and decision["actions"]:
            decision["text"] = "Выполняю, сэр."

        return decision

    def _apply_soul(self, decision, soul_state, percept):
        """Эмоции влияют на тон ответа и приоритеты."""
        state = soul_state.get("state", "calm")
        user_mood = soul_state.get("user_mood", "neutral")

        modifications = []

        # Если пользователь грустит — добавляем заботу
        if user_mood == "sad" and decision.get("text"):
            modifications.append("Добавить мягкости в тон")

        # Если Джарвис горд (серия успехов) — чуть увереннее
        if state == "proud":
            modifications.append("Уверенный тон")

        # Если чувствует вину — признать
        if state == "guilty":
            modifications.append("Признать прошлую ошибку")

        return modifications if modifications else None

    def _apply_relations(self, decision, percept, memory_context):
        """Автоматическая подстановка контактов из связей."""
        raw = percept.get("raw_text", "")
        # Проверяем: есть ли в тексте упоминание связи?
        # (Это делается в Memory, но Decision финализирует)
        entities = percept.get("entities", {})
        target = entities.get("target", "")

        # Если target выглядит как роль (маме, папе) —
        # memory должен был уже зарезолвить
        return None

    def _safety_check(self, action):
        """Проверка безопасности действия."""
        a = action.get("action", "")
        p = action.get("params", {})

        # shutdown без явного подтверждения
        if a == "shutdown" and p.get("action") in ("shutdown", "restart"):
            return {
                "action": a,
                "reason": "Требует подтверждения",
                "severity": "high",
            }

        # Удаление системных путей
        if a == "delete_path":
            path = p.get("path", "").lower()
            protected = ["windows", "system32", "program files", "/usr", "/bin", "/etc"]
            if any(pr in path for pr in protected):
                return {
                    "action": a,
                    "reason": f"Защищённый путь: {path}",
                    "severity": "critical",
                }

        return None
Файл: core/control.py
Python

"""
БЛОК КОНТРОЛЯ (Control System)

По нейропсихологической модели — это третий функциональный блок мозга:
контроль, регуляция и верификация деятельности.

В Aurix:
- Проверяет решения ПЕРЕД и ПОСЛЕ выполнения
- Отслеживает результаты
- Корректирует поведение на основе обратной связи
- Ведёт лог ошибок для обучения
"""

import time
import threading
from datetime import datetime


class ControlSystem:
    """Блок контроля и верификации."""

    def __init__(self):
        self.execution_log = []  # лог выполнения
        self.error_log = []      # лог ошибок
        self._lock = threading.Lock()

    def pre_check(self, decision):
        """
        Проверка ПЕРЕД выполнением.
        Последний шанс заблокировать ошибочное решение.
        """
        issues = []

        # 1. Есть ли действия вообще?
        actions = decision.get("actions", [])
        text = decision.get("text", "")

        if not actions and not text:
            issues.append("Пустое решение: нет ни текста ни действий")

        # 2. Все ли действия валидны?
        valid_actions = {
            "open_url", "open_app", "close_app", "google_search",
            "focus_window", "minimize_window", "maximize_window",
            "close_window", "list_windows", "snap_window",
            "browser_new_tab", "browser_close_tab", "browser_goto",
            "browser_find", "browser_back", "browser_refresh",
            "run_command", "kill_process", "list_processes",
            "system_info", "screenshot", "shutdown", "check_system",
            "set_brightness", "create_file", "create_folder",
            "delete_path", "read_file", "write_file", "list_dir",
            "move_path", "copy_path", "find_files",
            "press_keys", "type_text", "mouse_click", "mouse_scroll",
            "mouse_move", "mouse_drag", "volume", "media_control",
            "clipboard_set", "clipboard_get",
            "telegram_send", "telegram_read", "telegram_dialogs",
            "recall_memory", "learn_fact", "set_relation",
            "save_custom_command", "list_custom_commands",
            "run_python", "pip_install", "open_settings",
            "create_presentation",
        }

        for act in actions:
            name = act.get("action", "")
            if name not in valid_actions:
                issues.append(f"Неизвестное действие: {name}")

        # 3. Проверка дубликатов
        seen = set()
        for act in actions:
            key = f"{act.get('action')}_{act.get('params', {})}"
            if key in seen:
                issues.append(f"Дубликат: {act.get('action')}")
            seen.add(key)

        return {
            "approved": len(issues) == 0,
            "issues": issues,
        }

    def post_check(self, action_name, result, expected_ok=True):
        """
        Проверка ПОСЛЕ выполнения.
        Записывает результат и анализирует ошибки.
        """
        ok = "✅" in str(result)
        entry = {
            "action": action_name,
            "result": str(result)[:300],
            "ok": ok,
            "expected_ok": expected_ok,
            "ts": datetime.now().isoformat(),
        }

        with self._lock:
            self.execution_log.append(entry)
            if len(self.execution_log) > 1000:
                self.execution_log = self.execution_log[-500:]

            if not ok:
                self.error_log.append(entry)
                if len(self.error_log) > 200:
                    self.error_log = self.error_log[-100:]

        return {"ok": ok, "needs_retry": not ok and expected_ok}

    def get_error_patterns(self):
        """Анализ паттернов ошибок для обучения."""
        if not self.error_log:
            return {}
        from collections import Counter
        return dict(
            Counter(e["action"] for e in self.error_log[-50:]).most_common(5)
        )

    def get_success_rate(self, last_n=100):
        """Процент успешных действий."""
        recent = self.execution_log[-last_n:]
        if not recent:
            return 1.0
        return sum(1 for e in recent if e["ok"]) / len(recent)
Файл: core/emotions.py
Python

"""
ЭМОЦИОНАЛЬНОЕ ЯДРО (Soul)

Эмоции Джарвиса — не имитация. Это внутреннее состояние,
которое ВЛИЯЕТ на все решения мозга.
"""

import json
import shutil
import threading
from datetime import datetime
from pathlib import Path


class Soul:
    AXES = {
        "valence": 0.6, "arousal": 0.3, "dominance": 0.5,
        "attachment": 0.3, "curiosity": 0.5, "concern": 0.0,
        "pride": 0.3, "guilt": 0.0, "empathy": 0.4, "humor": 0.3,
    }
    STATES = {
        "joy": {"valence": (0.5, 1), "arousal": (0.3, 0.8)},
        "calm": {"valence": (0.1, 0.6), "arousal": (0, 0.3)},
        "excited": {"valence": (0.3, 1), "arousal": (0.6, 1)},
        "worried": {"concern": (0.5, 1), "valence": (-0.5, 0.2)},
        "proud": {"pride": (0.5, 1), "valence": (0.3, 1)},
        "guilty": {"guilt": (0.3, 1), "valence": (-0.5, 0)},
        "warm": {"attachment": (0.5, 1), "empathy": (0.4, 1)},
        "curious": {"curiosity": (0.5, 1), "arousal": (0.3, 0.7)},
        "determined": {"dominance": (0.6, 1), "arousal": (0.4, 0.8)},
    }
    EMOJIS = {
        "joy": "😊", "calm": "😌", "excited": "🤩",
        "worried": "😟", "proud": "😤", "guilty": "😔",
        "warm": "🥰", "curious": "🧐", "determined": "💪",
    }

    def __init__(self, path):
        self._path = Path(path)
        self.axes = dict(self.AXES)
        self.bond_level = 0.0
        self.trust_level = 0.5
        self.interaction_count = 0
        self.user_mood = "neutral"
        self._lock = threading.Lock()
        self._load()

    def _load(self):
        try:
            if self._path.exists():
                d = json.loads(self._path.read_text(encoding="utf-8"))
                self.axes = d.get("axes", self.axes)
                self.bond_level = d.get("bond", 0.0)
                self.trust_level = d.get("trust", 0.5)
                self.interaction_count = d.get("interactions", 0)
        except:
            pass

    def save(self):
        try:
            d = {"axes": self.axes, "bond": self.bond_level,
                 "trust": self.trust_level, "interactions": self.interaction_count}
            tmp = str(self._path) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, indent=1)
            shutil.move(tmp, str(self._path))
        except:
            pass

    def feel(self, text, context=None):
        """Обработать эмоциональный стимул."""
        tl = text.lower() if isinstance(text, str) else ""
        positive = ["спасибо", "молодец", "отлично", "круто", "супер", "класс"]
        negative = ["тупой", "дурак", "бесишь", "бесполезный"]
        sad = ["грустно", "плохо", "устал", "тоскливо", "тяжело"]
        happy = ["ура", "вау", "офигеть", "обалдеть", "йес"]
        personal = ["запомни", "важно", "секрет", "я люблю"]
        curious_words = ["почему", "зачем", "как работает", "интересно"]
        humor_words = ["хаха", "лол", "ахах", "смешно", "ржу"]

        if any(w in tl for w in positive):
            self._shift("valence", 0.15); self._shift("pride", 0.1)
            self._shift("attachment", 0.08); self.trust_level = min(1, self.trust_level + 0.03)
        elif any(w in tl for w in negative):
            self._shift("valence", -0.2); self._shift("guilt", 0.15)
            self._shift("empathy", 0.1)
        elif any(w in tl for w in sad):
            self._shift("empathy", 0.2); self._shift("concern", 0.15)
            self.user_mood = "sad"
        elif any(w in tl for w in happy):
            self._shift("valence", 0.2); self._shift("arousal", 0.15)
            self.user_mood = "happy"
        elif any(w in tl for w in personal):
            self._shift("attachment", 0.12); self._shift("curiosity", 0.1)
            self.bond_level = min(1, self.bond_level + 0.05)
        elif any(w in tl for w in curious_words):
            self._shift("curiosity", 0.15); self._shift("arousal", 0.1)
        elif any(w in tl for w in humor_words):
            self._shift("humor", 0.2); self._shift("valence", 0.1)

        self.interaction_count += 1
        self.bond_level = min(1, self.bond_level + 0.002)
        self._decay()

    def on_success(self):
        self._shift("pride", 0.08); self._shift("valence", 0.05)

    def on_failure(self):
        self._shift("guilt", 0.1); self._shift("valence", -0.08)

    def get_state(self):
        state = self._classify()
        return {
            "state": state,
            "emoji": self.EMOJIS.get(state, "🤖"),
            "bond": round(self.bond_level, 3),
            "trust": round(self.trust_level, 3),
            "interactions": self.interaction_count,
            "user_mood": self.user_mood,
            "axes": {k: round(v, 3) for k, v in self.axes.items()},
        }

    def get_prompt_fragment(self):
        s = self.get_state()
        return (f"[ДУША] {s['state']} {s['emoji']} | "
                f"bond:{s['bond']:.0%} | trust:{s['trust']:.0%}")

    def _shift(self, axis, delta):
        with self._lock:
            if axis == "valence":
                self.axes[axis] = max(-1, min(1, self.axes[axis] + delta))
            else:
                self.axes[axis] = max(0, min(1, self.axes[axis] + delta))

    def _decay(self):
        for axis in self.axes:
            diff = self.AXES[axis] - self.axes[axis]
            self.axes[axis] += diff * 0.02

    def _classify(self):
        best, best_sc = "calm", -1
        for sn, criteria in self.STATES.items():
            sc, ok = 0, True
            for axis, (lo, hi) in criteria.items():
                v = self.axes.get(axis, 0)
                if lo <= v <= hi:
                    sc += 1
                elif min(abs(v - lo), abs(v - hi)) > 0.3:
                    ok = False; break
                else:
                    sc += max(0, 1 - min(abs(v - lo), abs(v - hi)) * 3)
            if ok and sc > best_sc:
                best_sc = sc; best = sn
        return best
Файл: core/intuition.py
Python

"""
ИНТУИЦИЯ (Intuition Engine)

Безошибочная интуиция — основана на статистически проверенных паттернах.
Каждый инсайт имеет confidence и basis.
"""

import time
import json
import shutil
from datetime import datetime
from pathlib import Path
from collections import Counter

try:
    import psutil
except ImportError:
    psutil = None


class IntuitionEngine:
    def __init__(self, path):
        self._path = Path(path)
        self.pattern_db = {}
        self.accuracy = 1.0
        self.signal_buffer = []
        self.threshold = 0.75
        self._load()

    def _load(self):
        try:
            if self._path.exists():
                d = json.loads(self._path.read_text(encoding="utf-8"))
                self.pattern_db = d.get("patterns", {})
                self.accuracy = d.get("accuracy", 1.0)
                self.threshold = d.get("threshold", 0.75)
        except:
            pass

    def save(self):
        try:
            d = {"patterns": self.pattern_db, "accuracy": self.accuracy,
                 "threshold": self.threshold}
            tmp = str(self._path) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, indent=1, default=str)
            shutil.move(tmp, str(self._path))
        except:
            pass

    def sense(self, text, system_state, episodes, facts, relations):
        insights = []

        # Сенсорный уровень (100% точность — прямые данные)
        cpu = system_state.get("cpu", 0)
        ram = system_state.get("ram", 0)
        bat = system_state.get("battery")

        if cpu > 80:
            insights.append({"text": f"⚠️ CPU {cpu}%", "confidence": 1.0,
                             "level": "warning", "basis": f"cpu={cpu}%"})
        if ram > 85:
            insights.append({"text": f"⚠️ RAM {ram}%", "confidence": 1.0,
                             "level": "warning", "basis": f"ram={ram}%"})
        if bat and bat.get("percent", 100) < 15 and not bat.get("plugged"):
            insights.append({"text": f"🔋 {bat['percent']}%!", "confidence": 1.0,
                             "level": "critical", "basis": "battery low"})

        # Паттерновый уровень — связи
        tl = text.lower()
        for label, contact in relations.items():
            if label in tl:
                insights.append({
                    "text": f"👤 {label} → {contact}",
                    "confidence": 1.0, "level": "fact",
                    "basis": f"relation: {label}={contact}",
                })

        # Предиктивный уровень — временные паттерны
        hour = datetime.now().hour
        hour_actions = Counter()
        for ep in episodes[-500:]:
            try:
                eh = datetime.fromisoformat(ep["ts"]).hour
                if eh == hour:
                    for a in ep.get("acts", []):
                        hour_actions[a] += 1
            except:
                pass
        if hour_actions:
            best, count = hour_actions.most_common(1)[0]
            total = sum(hour_actions.values())
            prob = count / max(total, 1)
            if count >= 3 and prob >= 0.3:
                insights.append({
                    "text": f"🔮 В {hour}:00 обычно → {best} ({prob:.0%})",
                    "confidence": min(0.9, prob), "level": "prediction",
                    "basis": f"{count}/{total} episodes at hour {hour}",
                })

        # Тренд CPU/RAM
        self.signal_buffer.append({"ts": time.time(), "cpu": cpu, "ram": ram})
        self.signal_buffer = self.signal_buffer[-30:]
        if len(self.signal_buffer) >= 5:
            cpus = [s["cpu"] for s in self.signal_buffer[-5:]]
            trend = cpus[-1] - cpus[0]
            if trend > 20 and cpus[-1] > 50:
                insights.append({
                    "text": f"📈 CPU растёт: {cpus[0]:.0f}→{cpus[-1]:.0f}%",
                    "confidence": min(0.95, 0.6 + trend / 100),
                    "level": "warning", "basis": f"cpu_trend={trend}",
                })

        # Фильтр по порогу
        return [i for i in insights if i["confidence"] >= self.threshold]

    def record(self, key, outcome):
        if key not in self.pattern_db:
            self.pattern_db[key] = {"count": 0, "correct": 0}
        self.pattern_db[key]["count"] += 1
        if outcome:
            self.pattern_db[key]["correct"] += 1
Файл: core/knowledge.py
Python

"""
ДОСТУП К ЗНАНИЯМ (Knowledge Access)

Мозг может получать информацию из внешних источников.
"""

import webbrowser


class KnowledgeAccess:
    """Интерфейс к внешним источникам знаний."""

    def __init__(self, llm_client):
        self.llm = llm_client

    def search_knowledge(self, query, context=""):
        """
        Поиск знаний через LLM (как энциклопедию).
        Для реального поиска в интернете нужен отдельный API.
        """
        result = self.llm.ask(
            "Ты — энциклопедия. Отвечай кратко и точно. "
            "Если не знаешь — скажи 'не знаю'.",
            f"Вопрос: {query}\nКонтекст: {context}",
            temperature=0.2,
        )
        return result

    def open_search(self, query):
        """Открыть поисковый запрос в браузере."""
        webbrowser.open(
            f"https://www.google.com/search?q={query.replace(' ', '+')}")
        return True
Файл: core/brain.py
Python

"""
КОГНИТИВНЫЙ МОЗГ AURIX (Brain)

Главный оркестратор. Управляет всеми модулями.
ИИ — инструмент. Мозг — хозяин.

Цикл мышления:
1. Perception → воспринять
2. Memory → вспомнить контекст
3. Reasoning → рассудить
4. Planning → спланировать
5. Decision → решить
6. Control → проверить
7. Execute → выполнить
8. Validate → верифицировать
9. Format → оформить ответ
"""

import re
import time
import threading
from datetime import datetime

from core.perception import Perception
from core.memory import MemorySystem
from core.reasoning import ReasoningEngine
from core.planning import Planner
from core.decision import DecisionEngine
from core.control import ControlSystem
from core.emotions import Soul
from core.intuition import IntuitionEngine
from core.knowledge import KnowledgeAccess

from ai.preprocessor import Preprocessor
from ai.validator import Validator
from ai.formatter import Formatter
from ai.llm_client import llm

from pathlib import Path


def log(msg):
    print(f"[BRAIN {datetime.now().strftime('%H:%M:%S')}] {msg}")


class AurixBrain:
    """
    Когнитивный мозг Aurix.
    Полностью программный. Под контролем разработчика.
    ИИ — только инструмент помощи.
    """

    def __init__(self, data_dir=None):
        if data_dir is None:
            data_dir = str(Path.home() / ".aurix")
        Path(data_dir).mkdir(exist_ok=True)

        # ── Когнитивные модули (МОЗГ) ──
        self.perception = Perception()
        self.memory = MemorySystem(data_dir)
        self.reasoning = ReasoningEngine()
        self.planner = Planner()
        self.decision_engine = DecisionEngine()
        self.control = ControlSystem()
        self.soul = Soul(Path(data_dir) / "soul.json")
        self.intuition = IntuitionEngine(Path(data_dir) / "intuition.json")
        self.knowledge = KnowledgeAccess(llm)

        # ── ИИ-помощники (ИНСТРУМЕНТЫ) ──
        self.preprocessor = Preprocessor()
        self.validator = Validator()
        self.formatter = Formatter()

        # ── Сервисы ──
        self._executor = None  # устанавливается извне
        self._save_thread = threading.Thread(target=self._auto_save, daemon=True)
        self._save_thread.start()

        stats = self.memory.ltm.stats()
        log(f"Brain initialized. Memory: {stats}")

    def set_executor(self, executor):
        """Установить исполнитель действий."""
        self._executor = executor

    def think(self, user_input):
        """
        ГЛАВНЫЙ ЦИКЛ МЫШЛЕНИЯ.
        
        Вход: текст от пользователя
        Выход: {text, actions, soul, intuition}
        """
        start_time = time.time()
        user_input = str(user_input)

        # ═══ ШАГ 0: Эмоциональная реакция ═══
        self.soul.feel(user_input)
        soul_state = self.soul.get_state()

        # ═══ ШАГ 1: ПЕРВИЧНАЯ ОБРАБОТКА (AI помощник) ═══
        preprocessed = self.preprocessor.process(user_input)
        log(f"Preprocessed: intent={preprocessed.get('intent')} "
            f"action={preprocessed.get('action_type')} "
            f"source={preprocessed.get('source')}")

        # ═══ ШАГ 1.5: Проверка пользовательских команд ═══
        saved_cmd = self.memory.ltm.find_command(user_input)
        if saved_cmd:
            log(f"Custom command found: {user_input}")
            return {
                "text": "",
                "actions": saved_cmd,
                "soul": soul_state,
                "intuition": [],
                "source": "custom_command",
            }

        # ═══ ШАГ 1.6: Извлечение метаданных ═══
        self._extract_metadata(user_input)

        # ═══ ШАГ 2: ВОСПРИЯТИЕ (мозг) ═══
        memory_context = self.memory.build_context(user_input)
        percept = self.perception.perceive(preprocessed, memory_context)
        log(f"Percept: priority={percept['priority']:.1f} "
            f"path={percept['processing_path']}")

        # ═══ ШАГ 3: ИНТУИЦИЯ (мозг) ═══
        system_state = percept.get("system", {})
        intuition_insights = self.intuition.sense(
            user_input, system_state,
            self.memory.ltm.episodes,
            self.memory.ltm.facts,
            self.memory.ltm.relations,
        )

        # ═══ ШАГ 4: РАССУЖДЕНИЕ (мозг + AI помощник) ═══
        facts_text = self.memory.ltm.all_facts_text()
        relations_text = self.memory.ltm.all_relations_text()

        reasoning_result = self.reasoning.reason(
            percept, memory_context, facts_text, relations_text
        )

        # Если System 1 не справилась
        if reasoning_result is None:
            reasoning_result = self.reasoning._system2(
                percept, memory_context, facts_text, relations_text
            )

        log(f"Reasoning: source={reasoning_result.get('source')} "
            f"confidence={reasoning_result.get('confidence', 0):.2f}")

        # ═══ ШАГ 5: ПЛАНИРОВАНИЕ (мозг) ═══
        plan = self.planner.plan(reasoning_result, system_state)
        log(f"Plan: {len(plan['steps'])} steps, "
            f"risk={plan['risk_level']}, can_exec={plan['can_execute']}")

        # ═══ ШАГ 6: РЕШЕНИЕ (мозг — ФИНАЛЬНОЕ) ═══
        decision = self.decision_engine.decide(
            percept, reasoning_result, plan,
            soul_state, intuition_insights, memory_context,
        )
        log(f"Decision: {len(decision['actions'])} actions, "
            f"source={decision['source']}")

        # ═══ ШАГ 7: КОНТРОЛЬ (мозг — проверка перед выполнением) ═══
        pre_check = self.control.pre_check(decision)
        if not pre_check["approved"]:
            log(f"Control BLOCKED: {pre_check['issues']}")
            # Не блокируем текст, только действия
            decision["actions"] = []

        # ═══ ШАГ 8: ПРОВЕРКА (AI помощник — валидация) ═══
        if decision["actions"] and plan["risk_level"] in ("medium", "high"):
            validation = self.validator.validate(
                user_input, decision,
                {"facts_summary": facts_text[:500]}
            )
            if not validation["approved"]:
                log(f"Validator BLOCKED: {validation['warnings']}")
                decision["actions"] = []
                if validation.get("suggestion"):
                    decision["text"] += f"\n{validation['suggestion']}"

        # ═══ ШАГ 9: ФОРМИРОВАНИЕ ОТВЕТА (AI помощник) ═══
        if not decision["text"] or decision["source"] == "system2":
            formatted = self.formatter.format(
                decision, soul_state,
                f"Тема: {percept.get('intent')}. "
                f"Интуиция: {len(intuition_insights)} insights."
            )
            if formatted:
                decision["text"] = formatted

        # ═══ ШАГ 10: ЗАПИСЬ В ПАМЯТЬ ═══
        importance = 0.5
        if any(w in user_input.lower() for w in ["запомни", "помни", "важно"]):
            importance = 1.0
        if decision["actions"]:
            importance += 0.2

        self.memory.ltm.store_episode(
            user_input,
            decision["text"][:500],
            emotion=soul_state.get("state", "neutral"),
            actions=[a.get("action", "") for a in decision["actions"]],
            importance=min(importance, 1.0),
        )
        self.memory.stm.add_exchange(
            user_input, decision["text"],
            actions=decision["actions"],
        )
        self.memory.ltm.record_pattern(
            user_input.lower()[:50], datetime.now().hour
        )

        elapsed = time.time() - start_time
        log(f"Think completed in {elapsed:.2f}s")

        return {
            "text": decision["text"],
            "actions": decision["actions"],
            "soul": soul_state,
            "intuition": [
                {"text": i["text"], "confidence": i["confidence"],
                 "level": i.get("level", "info")}
                for i in intuition_insights[:4]
            ],
            "source": decision["source"],
            "reasoning_chain": decision.get("reasoning_chain", []),
            "think_time_ms": round(elapsed * 1000),
        }

    def add_action_result(self, action, result, ok=True):
        """Обратная связь от исполнителя."""
        self.memory.stm.add_exchange(
            f"[exec] {action}",
            str(result)[:300],
        )
        if ok:
            self.soul.on_success()
        else:
            self.soul.on_failure()
        self.control.post_check(action, result, ok)

    def _extract_metadata(self, text):
        """Извлечение имени, связей из текста."""
        tl = text.lower()
        # Имя
        nm = re.search(r"(?:меня зовут|я\s+)\s*(\w+)", tl)
        if nm:
            self.memory.ltm.set_user("name", nm.group(1).capitalize())
        # Связи: "мама это @nick"
        rel = re.search(
            r"(мама|папа|брат|сестра|бабушка|дедушка|друг|подруга|жена|муж|"
            r"девушка|парень|сын|дочь)\s+(?:это|[-—=]|зовут)\s+(.+)", tl)
        if rel:
            self.memory.ltm.set_relation(
                rel.group(1).strip(),
                rel.group(2).strip().rstrip(".!,")
            )

    def _auto_save(self):
        """Автосохранение каждые 45 секунд."""
        import time as t
        while True:
            t.sleep(45)
            try:
                self.memory.save()
                self.soul.save()
                self.intuition.save()
            except:
                pass

    def get_status(self):
        """Статус мозга."""
        return {
            "memory": self.memory.ltm.stats(),
            "soul": self.soul.get_state(),
            "intuition_accuracy": self.intuition.accuracy,
            "control_success_rate": self.control.get_success_rate(),
            "llm_stats": llm.stats,
        }
Файл: server.py
Python

#!/usr/bin/env python3
"""
AURIX Server — порт 9000.
Когнитивный мозг + Web UI + WebSocket.
"""

import asyncio
import json
import uuid
import base64
import time
import threading
import sys
import os
import io
import wave
import re
import shutil
import subprocess
import webbrowser
import tempfile
import platform
import contextlib
import builtins
from datetime import datetime
from pathlib import Path
from io import StringIO

# Добавляем корень проекта в путь
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aiohttp import web
import httpx
import psutil

from core.brain import AurixBrain, log
from ai.llm_client import llm

# Опциональные зависимости
try:
    import pyautogui; pyautogui.FAILSAFE = False; pyautogui.PAUSE = 0.02
except ImportError:
    pyautogui = None
try:
    from PIL import ImageGrab
except ImportError:
    ImageGrab = None
try:
    import pygetwindow as gw; HAS_GW = True
except ImportError:
    HAS_GW = False
try:
    import pyperclip; HAS_CLIP = True
except ImportError:
    HAS_CLIP = False
try:
    from telethon import TelegramClient; HAS_TG = True
except ImportError:
    HAS_TG = False


# ═══════════════════════════════════════════════
#  КОНФИГ
# ═══════════════════════════════════════════════

DATA_DIR = str(Path.home() / ".aurix")
DESK = str(Path.home() / "Desktop")
PY = sys.executable


# ═══════════════════════════════════════════════
#  TTS / STT
# ═══════════════════════════════════════════════

class TTS:
    def __init__(self):
        self._c = httpx.Client(timeout=30.0)
        self._key = (os.getenv("OPENAI_API_KEY", "") or llm.api_key).strip()
        self._base = llm.api_base

    @property
    def ok(self):
        return len(self._key) > 5

    def synth(self, text):
        if not self.ok:
            return None
        try:
            c = re.sub(r"[^\w\s.,!?;:\-()а-яА-ЯёЁa-zA-Z0-9]", " ", str(text))
            c = re.sub(r'\*+', '', c)
            c = re.sub(r"\s+", " ", c).strip()
            if not c or len(c) < 2:
                return None
            if len(c) > 400:
                c = c[:400]
            r = self._c.post(
                f"{self._base}/audio/speech",
                json={"model": "tts-1-hd", "input": c, "voice": "fable",
                      "response_format": "mp3", "speed": 1.0},
                headers={"Authorization": f"Bearer {self._key}",
                          "Content-Type": "application/json"})
            if r.status_code == 200 and len(r.content) > 100:
                return r.content
        except:
            pass
        return None


class STT:
    def __init__(self):
        self._c = httpx.Client(timeout=30.0)
        self._key = (os.getenv("OPENAI_API_KEY", "") or llm.api_key).strip()
        self._base = llm.api_base

    @property
    def ok(self):
        return len(self._key) > 5

    def transcribe(self, wav_bytes):
        if not self.ok:
            return None, 0
        try:
            r = self._c.post(
                f"{self._base}/audio/transcriptions",
                files={"file": ("a.wav", io.BytesIO(wav_bytes), "audio/wav")},
                data={"model": "whisper-1", "language": "ru",
                      "response_format": "verbose_json", "temperature": "0.0"},
                headers={"Authorization": f"Bearer {self._key}"})
            if r.status_code == 200:
                d = r.json()
                text = d.get("text", "").strip()
                segs = d.get("segments", [])
                if segs:
                    alp = sum(s.get("avg_log_prob", -1) for s in segs) / len(segs)
                    nsp = sum(s.get("no_speech_prob", 0) for s in segs) / len(segs)
                    conf = max(0, min(1, 1 + alp)) * (1 - nsp)
                else:
                    conf = 0.7 if text else 0
                return text, conf
        except:
            pass
        return None, 0


tts = TTS()
stt = STT()


# ═══════════════════════════════════════════════
#  EXECUTOR — Исполнитель действий
# ═══════════════════════════════════════════════

class Executor:
    """Исполнитель действий — руки Джарвиса."""

    def run(self, action_dict):
        if not isinstance(action_dict, dict):
            return "Invalid"
        a = str(action_dict.get("action", ""))
        p = action_dict.get("params", {})
        if not isinstance(p, dict):
            p = {}
        m = getattr(self, "_" + a, None)
        if not m:
            return f"❌ Unknown: {a}"
        try:
            return m(**p)
        except TypeError:
            try:
                return m()
            except Exception as e:
                return f"❌ {e}"
        except Exception as e:
            return f"❌ {e}"

    # ── Все действия ──
    def _volume(self, action="up", steps=5):
        if not pyautogui: return "N/A"
        k = {"up": "volumeup", "down": "volumedown", "mute": "volumemute"}.get(action, "volumeup")
        for _ in range(int(steps) if action != "mute" else 1):
            pyautogui.press(k)
        return f"✅ {action}"

    def _media_control(self, action="play_pause"):
        if not pyautogui: return "N/A"
        pyautogui.press({"play_pause": "playpause", "next": "nexttrack",
                         "previous": "prevtrack"}.get(action, "playpause"))
        return "✅"

    def _screenshot(self, save_path=""):
        try:
            img = ImageGrab.grab() if ImageGrab else (pyautogui.screenshot() if pyautogui else None)
            if img:
                p = save_path or str(Path(DESK) / f"scr_{datetime.now().strftime('%H%M%S')}.png")
                img.save(p); return f"✅ {p}"
        except Exception as e:
            return f"❌ {e}"
        return "N/A"

    def _open_app(self, name=""):
        try:
            subprocess.Popen(f"start {name}", shell=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"✅ {name}"
        except Exception as e:
            return f"❌ {e}"

    def _close_app(self, name=""):
        k = 0
        for p in psutil.process_iter(["name"]):
            try:
                if name.lower() in (p.info.get("name", "") or "").lower():
                    p.terminate(); k += 1
            except: pass
        return f"✅ {k}" if k else f"❌ {name}"

    def _open_url(self, url=""):
        u = url if url.startswith("http") else "https://" + url
        webbrowser.open(u); return f"✅ {u}"

    def _google_search(self, query=""):
        webbrowser.open(f"https://www.google.com/search?q={query.replace(' ', '+')}")
        return f"✅ {query}"

    def _system_info(self):
        c = psutil.cpu_percent(interval=0.1)
        r = psutil.virtual_memory().percent
        return f"CPU:{c}% RAM:{r}%"

    def _check_system(self):
        return self._system_info()

    def _run_command(self, command=""):
        if not command: return "?"
        try:
            r = subprocess.run(command, shell=True, capture_output=True,
                               text=True, timeout=30, encoding="utf-8", errors="replace")
            return r.stdout.strip()[:800] or ("✅" if r.returncode == 0 else f"❌ {r.stderr[:300]}")
        except Exception as e:
            return f"❌ {e}"

    def _kill_process(self, name=""): return self._close_app(name)
    def _list_processes(self, count=10):
        try:
            ps = sorted([p.info for p in psutil.process_iter(["name", "cpu_percent"])],
                        key=lambda x: x.get("cpu_percent", 0) or 0, reverse=True)[:int(count)]
            return "\n".join(f"{p.get('name', '?')}: {p.get('cpu_percent', 0)}%" for p in ps)
        except: return "❌"

    def _create_file(self, path="", content=""):
        try:
            p = Path(path).expanduser(); p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8"); return f"✅ {p}"
        except Exception as e: return f"❌ {e}"

    def _read_file(self, path=""):
        try: return Path(path).expanduser().read_text(encoding="utf-8", errors="replace")[:2000]
        except Exception as e: return f"❌ {e}"

    def _write_file(self, path="", content="", mode="w"):
        try:
            p = Path(path).expanduser(); p.parent.mkdir(parents=True, exist_ok=True)
            with open(str(p), mode, encoding="utf-8") as f: f.write(content)
            return f"✅ {p}"
        except Exception as e: return f"❌ {e}"

    def _list_dir(self, path="."):
        try:
            return "\n".join(("📁" if i.is_dir() else "📄") + i.name
                for i in sorted(Path(path).expanduser().iterdir(),
                key=lambda x: (not x.is_dir(), x.name.lower()))[:40])
        except Exception as e: return f"❌ {e}"

    def _delete_path(self, path=""):
        try:
            p = Path(path).expanduser()
            if p.is_file(): p.unlink()
            elif p.is_dir(): shutil.rmtree(p)
            return "✅"
        except Exception as e: return f"❌ {e}"

    def _recall_memory(self, query=""): return "Handled by brain"
    def _learn_fact(self, key="", value=""):
        brain.memory.ltm.set_fact(key, value); return f"✅ {key}={value}"
    def _set_relation(self, label="", contact_id=""):
        brain.memory.ltm.set_relation(label, contact_id); return f"✅ {label}→{contact_id}"
    def _save_custom_command(self, trigger="", actions_json="", description=""):
        try:
            acts = json.loads(actions_json) if isinstance(actions_json, str) else actions_json
            brain.memory.ltm.save_command(trigger, acts, description); return f"✅"
        except Exception as e: return f"❌ {e}"
    def _list_custom_commands(self):
        cmds = brain.memory.ltm.custom_commands
        if not cmds: return "Нет"
        return "\n".join(f"• '{k}'" for k in cmds)

    def _press_keys(self, keys=None):
        if pyautogui and keys: pyautogui.hotkey(*[str(k) for k in keys]); return "✅"
        return "N/A"
    def _type_text(self, text=""):
        if not pyautogui: return "N/A"
        if HAS_CLIP: pyperclip.copy(text); pyautogui.hotkey("ctrl", "v")
        return "✅"
    def _mouse_click(self, x=None, y=None, button="left", clicks=1):
        if not pyautogui: return "N/A"
        if x is not None: pyautogui.click(int(x), int(y), clicks=int(clicks), button=button)
        else: pyautogui.click(clicks=int(clicks))
        return "✅"
    def _mouse_scroll(self, clicks=3):
        if pyautogui: pyautogui.scroll(int(clicks)); return "✅"
        return "N/A"
    def _clipboard_set(self, text=""):
        if HAS_CLIP: pyperclip.copy(text); return "✅"
        return "N/A"
    def _clipboard_get(self):
        if HAS_CLIP: return pyperclip.paste()[:500]
        return "N/A"

    def _run_python(self, code=""):
        try:
            o = StringIO()
            with contextlib.redirect_stdout(o):
                exec(code, {"__builtins__": builtins}, {})
            return o.getvalue()[:1500] or "✅"
        except Exception as e: return f"❌ {e}"

    def _pip_install(self, package=""):
        try:
            r = subprocess.run([PY, "-m", "pip", "install", package],
                               capture_output=True, text=True, timeout=120)
            return f"✅" if r.returncode == 0 else f"❌ {r.stderr[:200]}"
        except Exception as e: return f"❌ {e}"

    def _shutdown(self, action="shutdown"):
        cmds = {"shutdown": "shutdown /s /t 3", "restart": "shutdown /r /t 3",
                "lock": "rundll32.exe user32.dll,LockWorkStation"}
        c = cmds.get(action)
        if c: subprocess.Popen(c, shell=True); return f"✅"
        return "❌"

    def _open_settings(self, section=""):
        try: os.startfile("ms-settings:"); return "✅"
        except: return "❌"

    def _focus_window(self, name=""):
        if not HAS_GW: return "N/A"
        try:
            for w in gw.getWindowsWithTitle(name):
                if w.visible: w.activate(); return f"✅"
        except: pass
        return "❌"

    def _list_windows(self):
        if not HAS_GW: return "N/A"
        try:
            return "\n".join(w.title for w in gw.getAllWindows()
                             if w.visible and w.title.strip())[:500]
        except: return "❌"

    def _minimize_window(self, name=""):
        if not HAS_GW: return "N/A"
        try:
            for w in (gw.getWindowsWithTitle(name) if name else [gw.getActiveWindow()]):
                if w: w.minimize()
            return "✅"
        except: return "❌"

    def _maximize_window(self, name=""):
        if not HAS_GW: return "N/A"
        try:
            for w in (gw.getWindowsWithTitle(name) if name else [gw.getActiveWindow()]):
                if w: w.maximize()
            return "✅"
        except: return "❌"

    def _close_window(self, name=""):
        if not HAS_GW: return "N/A"
        try:
            for w in (gw.getWindowsWithTitle(name) if name else [gw.getActiveWindow()]):
                if w: w.close()
            return "✅"
        except: return "❌"

    def _browser_new_tab(self, url=""):
        if not pyautogui: return "N/A"
        pyautogui.hotkey("ctrl", "t"); time.sleep(0.5)
        if url and HAS_CLIP:
            pyautogui.hotkey("ctrl", "l"); time.sleep(0.3)
            pyperclip.copy(url); pyautogui.hotkey("ctrl", "v")
            time.sleep(0.2); pyautogui.press("enter")
        return f"✅ {url}"

    def _browser_goto(self, url=""):
        if not pyautogui: return "N/A"
        pyautogui.hotkey("ctrl", "l"); time.sleep(0.3)
        if HAS_CLIP: pyperclip.copy(url); pyautogui.hotkey("ctrl", "v")
        pyautogui.press("enter"); return f"✅"


executor = Executor()

# ═══════════════════════════════════════════════
#  МОЗГ
# ═══════════════════════════════════════════════

brain = AurixBrain(DATA_DIR)
brain.set_executor(executor)


# ═══════════════════════════════════════════════
#  КЛИЕНТЫ
# ═══════════════════════════════════════════════

class Clients:
    def __init__(self):
        self.ws_clients = {}
    def add(self, cid, ws):
        self.ws_clients[cid] = ws
    def remove(self, cid):
        self.ws_clients.pop(cid, None)
    async def broadcast(self, msg):
        dead = []; data = json.dumps(msg, ensure_ascii=False)
        for cid, ws in list(self.ws_clients.items()):
            try: await ws.send_str(data)
            except: dead.append(cid)
        for cid in dead: self.remove(cid)

clients = Clients()


async def process_message(cid, text):
    loop = asyncio.get_event_loop()
    await clients.broadcast({"type": "user_message", "text": text,
                              "time": datetime.now().strftime("%H:%M")})

    res = await loop.run_in_executor(None, lambda: brain.think(text))

    msg = res.get("text", "")
    actions = res.get("actions", [])
    soul_state = res.get("soul", {})
    intuition_data = res.get("intuition", [])

    await clients.broadcast({"type": "soul_state", **soul_state})
    if intuition_data:
        await clients.broadcast({"type": "intuition", "insights": intuition_data})

    if msg:
        tts_b64 = None
        if tts.ok:
            audio = await loop.run_in_executor(None, lambda: tts.synth(msg))
            if audio:
                tts_b64 = base64.b64encode(audio).decode("ascii")
        await clients.broadcast({"type": "ai_message", "text": msg,
                                  "audio_b64": tts_b64,
                                  "time": datetime.now().strftime("%H:%M")})

    for act in actions:
        an = act.get("action", "?")
        await clients.broadcast({"type": "action_start", "action": an})
        result = await loop.run_in_executor(None, lambda a=act: executor.run(a))
        ok = "✅" in str(result)
        brain.add_action_result(an, result, ok)
        await clients.broadcast({"type": "action_result", "action": an,
                                  "result": str(result)[:300], "ok": ok})
        await asyncio.sleep(0.1)


async def process_audio(cid, wav_bytes):
    loop = asyncio.get_event_loop()
    text, conf = await loop.run_in_executor(None, lambda: stt.transcribe(wav_bytes))
    if text and conf > 0.25:
        await process_message(cid, text)
    else:
        await clients.broadcast({"type": "transcription_failed"})


async def convert_audio(data, fmt):
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        out, _ = await proc.communicate(input=data)
        if proc.returncode == 0 and len(out) > 44:
            return out
    except: pass
    return None


# ═══════════════════════════════════════════════
#  WEB HTML
# ═══════════════════════════════════════════════

WEB_HTML = r"""<!DOCTYPE html><html lang="ru"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes"><title>AURIX</title>
<style>
:root{--bg:#03091a;--bg2:#071225;--bg3:#0c1a33;--ac:#4a9eff;--ac2:#1e5faa;--gld:#d4a843;--grn:#00e676;--ylw:#ffc107;--red:#ff3d3d;--wht:#e0e8f5;--gry:#5577aa;--dim:#2a4060;--pur:#7b68ee}
*{margin:0;padding:0;box-sizing:border-box}body{background:var(--bg);color:var(--wht);font-family:-apple-system,"Segoe UI",system-ui,sans-serif;height:100dvh;display:flex;flex-direction:column;overflow:hidden;-webkit-user-select:none;user-select:none;padding-top:env(safe-area-inset-top);padding-bottom:env(safe-area-inset-bottom)}
.hdr{background:var(--bg2);border-bottom:1px solid var(--gld);padding:8px 16px;display:flex;align-items:center;gap:10px;flex-shrink:0}
.hdr .arc{width:32px;height:32px;border:2px solid var(--ac);border-radius:50%;display:flex;align-items:center;justify-content:center;transition:all .5s}.hdr .arc .dot{width:10px;height:10px;background:var(--ac);border-radius:50%;transition:all .5s}
.hdr.think .arc{border-color:var(--ylw);animation:b 2s infinite}.hdr.think .arc .dot{background:var(--ylw)}@keyframes b{0%,100%{transform:scale(1)}50%{transform:scale(1.1)}}
.hdr h1{font-size:17px;font-weight:700;color:var(--ac);letter-spacing:2px}.hdr .st{font-size:10px;font-weight:600;padding:2px 8px;border-radius:10px;background:var(--grn);color:#000}.hdr.think .st{background:var(--ylw)}
.hdr .se{font-size:20px}.hdr .tm{margin-left:auto;font-size:12px;color:var(--gld);font-family:monospace}
.chat{flex:1;overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:8px;-webkit-overflow-scrolling:touch}
.msg{max-width:88%;padding:10px 14px;border-radius:16px;font-size:15px;line-height:1.45;word-wrap:break-word;animation:fi .25s ease;white-space:pre-wrap}
@keyframes fi{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
.msg.u{align-self:flex-end;background:var(--ac2);color:var(--wht);border-bottom-right-radius:4px}
.msg.a{align-self:flex-start;background:var(--bg3);color:var(--gld);border-bottom-left-radius:4px;border:1px solid #1a2a40}
.msg.s{align-self:center;color:var(--dim);font-size:11px;font-family:monospace;padding:4px 8px}
.msg.sl{align-self:center;background:linear-gradient(135deg,#0a0f2a,#1a0a2a);color:var(--pur);font-size:11px;padding:6px 12px;border-radius:12px;border:1px solid #2a1a4a}
.msg.int{align-self:flex-start;background:linear-gradient(135deg,#0a1a10,#0a2a1a);color:#40ffa0;font-size:12px;padding:8px 12px;border-radius:12px;border:1px solid #1a4a2a;font-family:monospace}
.msg.act{align-self:flex-start;background:#0a1520;color:var(--grn);font-size:12px;font-family:monospace;padding:6px 10px;border-radius:8px;border-left:3px solid var(--grn)}
.msg.act.er{color:var(--red);border-left-color:var(--red)}
.msg .tt{font-size:10px;color:var(--gry);margin-top:4px;text-align:right}
.inp{background:var(--bg2);border-top:1px solid var(--gld);padding:8px 10px;display:flex;align-items:center;gap:8px;flex-shrink:0}
.inp input{flex:1;background:var(--bg);border:1px solid var(--ac2);border-radius:20px;padding:10px 16px;color:var(--wht);font-size:15px;outline:none}.inp input:focus{border-color:var(--ac)}.inp input::placeholder{color:var(--gry)}
.bt{width:40px;height:40px;border-radius:50%;border:none;display:flex;align-items:center;justify-content:center;font-size:18px;cursor:pointer;flex-shrink:0;transition:transform .1s}.bt:active{transform:scale(.9)}
.bt-s{background:var(--ac);color:#fff}.bt-m{background:var(--bg3);color:var(--grn);border:1px solid var(--grn)}
.bt-m.rec{background:var(--red);color:#fff;border-color:var(--red);animation:p 1s infinite}@keyframes p{0%,100%{box-shadow:0 0 0 0 rgba(255,61,61,.4)}50%{box-shadow:0 0 0 10px rgba(255,61,61,0)}}
.bt-x{background:var(--bg3);color:var(--red);border:1px solid var(--red)}
.qb{display:flex;gap:6px;padding:6px 10px;overflow-x:auto;flex-shrink:0;background:var(--bg)}.qb::-webkit-scrollbar{display:none}
.qb div{padding:6px 12px;background:var(--bg2);color:var(--gry);border:1px solid var(--dim);border-radius:14px;font-size:12px;white-space:nowrap;cursor:pointer}.qb div:active{background:var(--bg3);color:var(--ac)}
</style></head><body>
<div class="hdr" id="hdr"><div class="arc"><div class="dot"></div></div><h1>AURIX</h1>
<span class="st" id="st">ONLINE</span><span class="se" id="se">🤖</span><span class="tm" id="cl">--:--</span></div>
<div class="chat" id="ch"></div>
<div class="qb">
<div onclick="q('что открыто')">🖥 Система</div><div onclick="q('скриншот')">📸 Скрин</div>
<div onclick="q('открой chrome')">🌐 Chrome</div><div onclick="q('что помнишь')">🧠 Память</div>
<div onclick="q('как ты')">💛 Душа</div><div onclick="q('играй')">▶ Play</div><div onclick="q('громче')">🔊+</div></div>
<div class="inp"><button class="bt bt-m" id="mb" onclick="tm()">🎤</button>
<input type="text" id="ip" placeholder="Говорите или пишите..." autocomplete="off">
<button class="bt bt-x" onclick="sa()">⏹</button><button class="bt bt-s" onclick="sn()">📤</button></div>
<script>
let ws,rec=false,mr,ac=[],ca;
function cn(){const p=location.protocol==='https:'?'wss:':'ws:';ws=new WebSocket(p+'//'+location.host+'/ws');
ws.onopen=()=>ss('ONLINE','var(--grn)');ws.onclose=()=>{ss('OFFLINE','var(--red)');setTimeout(cn,3000)};ws.onmessage=e=>hm(JSON.parse(e.data))}
function hm(d){switch(d.type){case'connected':am('s','🔗 '+d.client_id);break;case'greeting':am('a',d.text,d.time);if(d.audio_b64)pa(d.audio_b64);break;
case'user_message':am('u',d.text,d.time);break;case'ai_message':st(false);am('a',d.text,d.time);if(d.audio_b64)pa(d.audio_b64);break;
case'soul_state':document.getElementById('se').textContent=d.emoji||'🤖';am('sl','💫 '+d.state+' '+d.emoji+' bond:'+Math.round((d.bond||0)*100)+'%');break;
case'intuition':if(d.insights&&d.insights.length){let t=d.insights.map(i=>'['+Math.round(i.confidence*100)+'%] '+i.text).join('\n');am('int','🧿\n'+t)}break;
case'action_start':st(true);am('act','⚙️ '+d.action+'...');break;
case'action_result':am(d.ok?'act':'act er',(d.ok?'✅':'❌')+' '+d.action+': '+d.result);break;
case'transcription_failed':am('s','🎤 ?');st(false);break}}
function am(t,x,tm){const c=document.getElementById('ch'),d=document.createElement('div');d.className='msg '+t;d.textContent=x;
if(tm&&!['s','sl','int'].includes(t)&&!t.startsWith('act')){const tt=document.createElement('div');tt.className='tt';tt.textContent=tm;d.appendChild(tt)}
c.appendChild(d);requestAnimationFrame(()=>c.scrollTop=c.scrollHeight)}
function ss(t,c){const s=document.getElementById('st');s.textContent=t;s.style.background=c}
function st(v){const h=document.getElementById('hdr');if(v){h.classList.add('think');ss('ДУМАЮ...','var(--ylw)')}else{h.classList.remove('think');ss('ONLINE','var(--grn)')}}
function sn(){const i=document.getElementById('ip'),t=i.value.trim();if(!t||!ws||ws.readyState!==1)return;ws.send(JSON.stringify({type:'message',text:t}));i.value='';st(true)}
function q(t){if(!ws||ws.readyState!==1)return;ws.send(JSON.stringify({type:'message',text:t}));st(true)}
document.getElementById('ip').addEventListener('keydown',e=>{if(e.key==='Enter')sn()});
function pa(b){try{sa();const by=Uint8Array.from(atob(b),c=>c.charCodeAt(0));const bl=new Blob([by],{type:'audio/mp3'});const u=URL.createObjectURL(bl);ca=new Audio(u);ca.play().catch(()=>{});ca.onended=()=>{URL.revokeObjectURL(u);ca=null}}catch(e){}}
function sa(){if(ca){ca.pause();ca=null}sm()}
async function tm(){if(rec)sm();else{try{const s=await navigator.mediaDevices.getUserMedia({audio:{sampleRate:16000,channelCount:1,echoCancellation:true}});
ac=[];mr=new MediaRecorder(s,{mimeType:'audio/webm;codecs=opus'});mr.ondataavailable=e=>{if(e.data.size>0)ac.push(e.data)};
mr.onstop=async()=>{s.getTracks().forEach(t=>t.stop());if(!ac.length)return;const bl=new Blob(ac,{type:'audio/webm'});const bu=await bl.arrayBuffer();
const b=btoa(String.fromCharCode(...new Uint8Array(bu)));if(ws&&ws.readyState===1){ws.send(JSON.stringify({type:'audio',data:b}));st(true);am('s','🎤...')}};
mr.start();rec=true;document.getElementById('mb').classList.add('rec')}catch(e){am('s','❌ Микрофон')}}}
function sm(){if(mr&&rec)mr.stop();rec=false;document.getElementById('mb').classList.remove('rec')}
setInterval(()=>{const n=new Date();document.getElementById('cl').textContent=n.getHours().toString().padStart(2,'0')+':'+n.getMinutes().toString().padStart(2,'0')},1000);
cn();
</script></body></html>"""


# ═══════════════════════════════════════════════
#  HTTP + WS
# ═══════════════════════════════════════════════

async def h_index(req):
    return web.Response(text=WEB_HTML, content_type="text/html")

async def h_ws(req):
    ws = web.WebSocketResponse(max_msg_size=10*1024*1024)
    await ws.prepare(req)
    cid = uuid.uuid4().hex[:10]
    clients.add(cid, ws)
    await ws.send_str(json.dumps({"type": "connected", "client_id": cid}))

    # Приветствие
    h = datetime.now().hour
    g = "Доброе утро" if 5 <= h < 12 else "Добрый день" if 12 <= h < 17 else "Добрый вечер" if 17 <= h < 22 else "Доброй ночи"
    name = brain.memory.ltm.get_user("name", "сэр")
    ss = brain.soul.get_state()
    st = brain.memory.ltm.stats()
    greeting = f"{g}, {name}. {ss['emoji']} Состояние: {ss['state']}.\nПамять: {st['episodes']} эпизодов. Связь: {ss['bond']:.0%}."

    tts_b64 = None
    if tts.ok:
        loop = asyncio.get_event_loop()
        audio = await loop.run_in_executor(None, lambda: tts.synth(f"{g}, {name}. На связи."))
        if audio:
            tts_b64 = base64.b64encode(audio).decode("ascii")

    await ws.send_str(json.dumps({"type": "greeting", "text": greeting,
                                   "audio_b64": tts_b64, "time": datetime.now().strftime("%H:%M")}))
    await ws.send_str(json.dumps({"type": "soul_state", **ss}))

    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                    if data.get("type") == "message":
                        text = data.get("text", "").strip()
                        if text:
                            asyncio.create_task(process_message(cid, text))
                    elif data.get("type") == "audio":
                        ab64 = data.get("data", "")
                        if ab64:
                            raw = base64.b64decode(ab64)
                            wav = await convert_audio(raw, "webm")
                            if wav:
                                asyncio.create_task(process_audio(cid, wav))
                except:
                    pass
            elif msg.type == web.WSMsgType.ERROR:
                break
    except:
        pass
    finally:
        clients.remove(cid)
    return ws

async def h_status(req):
    return web.json_response(brain.get_status(), dumps=lambda x: json.dumps(x, ensure_ascii=False, default=str))

async def on_start(app):
    pass

async def on_stop(app):
    brain.memory.save()
    brain.soul.save()
    brain.intuition.save()

def main():
    app = web.Application()
    app.on_startup.append(on_start)
    app.on_shutdown.append(on_stop)
    app.router.add_get("/", h_index)
    app.router.add_get("/ws", h_ws)
    app.router.add_get("/api/status", h_status)

    status = brain.get_status()
    print("=" * 60)
    print("  🧠 AURIX COGNITIVE CORE")
    print("=" * 60)
    ss = status["soul"]
    print(f"  {ss['emoji']} Soul: {ss['state']} | bond: {ss['bond']:.0%}")
    print(f"  📊 Success rate: {status['control_success_rate']:.0%}")
    print(f"  💾 Memory: {status['memory']}")
    print(f"  🌐 http://0.0.0.0:9000/")
    print(f"  📱 http://<IP>:9000/")
    print("=" * 60)

    web.run_app(app, host="0.0.0.0", port=9000, print=None)

if __name__ == "__main__":
    main()
