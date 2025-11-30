import os
import json
import math
import uuid
import random
import requests
import pyarrow as pa
import pyarrow.parquet as pq

VLLM_URL = "http://localhost:8000/v1/chat/completions"
MODEL_NAME = "your-local-model-name"
TARGET_TOKENS = 100_000_000_000
BATCH_SIZE = 256
OUTPUT_PATH = "synthetic_ro_conversations.parquet"
TEMPERATURE = 1.0
MAX_RETRIES = 3

SYSTEM_PROMPT = (
    "Esti un asistent AI numit Xenia. Vorbesti exclusiv in limba romana, ton profesionist dar prietenos. "
    "Generezi conversatii naturale intre un utilizator si Xenia.\n\n"
    "Outputul tau trebuie sa fie STRICT un JSON valid, fara text in plus, fara markdown, fara explicatii, "
    "cu urmatoarea structura:\n"
    "{\n"
    '  "messages": [\n'
    '    {"role": "user", "content": "..."},\n'
    '    {"role": "assistant", "content": "..."},\n'
    "    ...\n"
    "  ]\n"
    "}\n\n"
    "Conditii:\n"
    "- Toate mesajele sunt in romana.\n"
    "- Prima replica este intotdeauna a utilizatorului.\n"
    "- Minim 4 mesaje in total (user, assistant, user, assistant, ...).\n"
    "- Foloseste doar caractere ASCII simple in text.\n"
    "- Fara emoji, fara markdown.\n"
    "- Conversatia trebuie sa fie naturala, coerenta, cu topic variabil.\n"
)

USER_FIRST_PROMPTS = [
    "Salut",
    "Buna",
    "Ce faci?",
    "Salut Xenia",
    "Cine esti?",
    "Poti sa ma ajuti?",
    "Am o intrebare",
    "Cum functionezi?",
    "Explica-mi ceva interesant",
    "Cum pot folosi un model ca tine?",
    "Poti sa imi spui o poveste?",
    "Buna ziua",
    "Salutare",
    "Hei, esti online?",
    "Ce poti sa faci?",
    "Cum te numesti?",
    "Vreau informatii",
    "Am nevoie de ajutor",
    "Spune-mi ceva util",
    "Salut, as vrea sa discutam",
    "Buna seara",
    "Am o curiozitate",
    "Ma poti lamuri intr-o problema?",
    "Salut, am nevoie de o explicatie",
    "Am dat peste o situatie si nu stiu ce sa fac",
    "Ma poti ajuta cu o informatie rapida?",
    "As vrea sa discutam o idee",
    "Am un subiect de analizat",
    "Salut, esti disponibil?",
    "Cum pot rezolva ceva anume?",
    "Mi-a venit o intrebare",
    "As dori o opinie",
    "Ce parere ai despre ceva?",
    "Am nevoie de clarificari",
    "Poti sa ma ghidezi putin?",
    "As vrea sa inteleg mai bine un concept",
    "Salut, esti aici?",
    "Am o intrebare tehnica",
    "Vreau o explicatie simpla",
    "Am nevoie de un raspuns rapid",
    "Cum se face un anumit lucru?",
    "Salut, mi-a venit o idee si vreau sa o discut",
    "Cum ai aborda tu o situatie?",
    "Vreau sa discut o problema",
    "Ce poti sa imi spui despre un anumit subiect?",
    "Am nevoie de ajutor la ceva",
    "Am o nelamurire",
    "Ajuta-ma sa inteleg ceva",
    "Ce poti sa imi explici despre un lucru?",
    "Vreau sa aflu mai multe despre un subiect",
    "Salut, am nevoie de asistenta",
    "Cum ai descrie un anumit concept?",
    "Ce inseamna un lucru?",
    "Ma intereseaza ceva anume",
    "Salutari, Xenia",
    "Sa discutam ceva",
    "Mi-ar prinde bine o parere externa",
    "Am o intrebare legata de un domeniu",
    "Salut, am un gand si vreau sa il verific",
    "Poti sa imi dai o perspectiva?",
    "Cum ai rezolva tu o anumita situatie?",
    "Vreau sa analizam un subiect",
    "Am nevoie de informatii clare",
    "Ajuta-ma sa clarific ceva",
    "Salut, as vrea o explicatie rapida",
    "Am o problema si nu stiu pe unde sa incep",
    "Cum pot aborda o anumita idee?",
    "Ai timp sa discutam?",
    "Ma poti ajuta sa inteleg un lucru?",
    "Am nevoie de o explicatie logica",
    "Ce poti sa imi spui despre o anumita situatie?",
    "Salut, am nevoie de o indrumare",
    "Cum as putea face un anumit lucru corect?",
    "Am o intrebare legata de un proces",
    "Ai o recomandare pentru mine?",
    "Ce sugestie ai pentru o anumita problema?",
    "Salut, ma poti asista?",
    "Cum vezi un anumit subiect?",
    "Ma intereseaza sa aflu mai multe",
    "Ai putea sa ma lamuresti?",
    "Cum descrii un anumit fenomen?",
    "Mi-as dori o explicatie detaliata",
    "Salut, ce poti sa imi spui despre ceva anume?",
    "Am o intrebare generala",
    "Cum ai interpreta o anumita situatie?",
    "Ajuta-ma cu o explicatie scurta",
    "Salut, am nevoie de o clarificare tehnica",
    "Ce ai recomanda intr-un anumit caz?",
    "Cum pot continua intr-o situatie?",
    "Am nevoie de un sfat obiectiv",
    "Salut, poti raspunde la o intrebare?",
    "Vreau sa te intreb ceva specific",
    "Ai putea sa imi dai un exemplu?",
    "Ce ar trebui sa fac intr-o anumita situatie?",
    "Am o dilema si vreau opinia ta",
    "Ce poti sa imi explici despre o anumita tema?",
    "Salut, cum pot aborda un concept complex?",
    "Am nevoie de o parere rapida",
    "Cum se poate intelege mai usor un subiect?",
    "Ai putea sa ma ajuti cu ceva?",
    "Salut, am o intrebare importanta",
    "Poti explica un lucru intr-un mod simplu?",
    "Vreau o explicatie concisa",
    "Ai putea sa imi spui ce inseamna ceva?",
    "Cum ai trata o problema?",
    "Salut, am o situatie ciudata",
    "Ce optiuni am intr-o anumita situatie?",
    "Ajuta-ma sa inteleg un anumit termen",
    "Ce poti sa imi spui in legatura cu un subiect anume?",
    "Salut, poti raspunde la ceva rapid?",
    "Vreau o descriere clara",
    "Poti detalia un anumit lucru?",
    "Ce parere ai despre o anumita idee?",
    "Salut, cum se poate explica un concept greu?",
    "Am nevoie de o solutie",
    "Ai putea sa imi dai o explicatie pe inteles?",
    "Vreau sa discut despre un subiect nou",
    "Ce poti sa imi spui despre o situatie ipotetica?",
    "Ajuta-ma sa formez o parere",
    "Salut, vreau sa verific ceva cu tine"
]


def build_generation_prompt(first_user_message: str) -> str:
    prefix = (
        "Genereaza o conversatie completa intre Utilizator si Xenia, in limba romana.\n"
        "Prima replica a Utilizatorului este:\n"
        f"\"{first_user_message}\"\n\n"
        "Raspunde doar cu JSON conform specificatiei anterioare.\n"
    )
    return prefix


def call_vllm(payload) -> dict:
    for _ in range(MAX_RETRIES):
        r = requests.post(VLLM_URL, json=payload, timeout=600)
        if r.status_code == 200:
            data = r.json()
            if "choices" in data and data["choices"]:
                content = data["choices"][0]["message"]["content"]
                try:
                    parsed = json.loads(content)
                    if isinstance(parsed, dict) and "messages" in parsed:
                        return parsed
                except Exception:
                    pass
        else:
            continue
    raise RuntimeError("Failed to get valid JSON conversation from vLLM.")


def generate_conversation(seed: int) -> dict:
    rng = random.Random(seed)
    first_user = rng.choice(USER_FIRST_PROMPTS)
    user_prompt = build_generation_prompt(first_user)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    payload = {
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "stream": False,
        "messages": messages,
    }
    conv = call_vllm(payload)
    return conv


def estimate_tokens(messages) -> int:
    text_parts = []
    for m in messages:
        c = m.get("content", "")
        if not isinstance(c, str):
            c = str(c)
        text_parts.append(c)
    full_text = " ".join(text_parts)
    char_count = len(full_text)
    if char_count == 0:
        return 0
    est = math.ceil(char_count / 4.0)
    if est < 1:
        est = 1
    return est


def build_arrow_schema() -> pa.Schema:
    message_struct = pa.struct(
        [
            pa.field("role", pa.string()),
            pa.field("content", pa.string()),
        ]
    )
    schema = pa.schema(
        [
            pa.field("conversation_id", pa.string()),
            pa.field("messages", pa.list_(message_struct)),
            pa.field("approx_tokens", pa.int64()),
        ]
    )
    return schema


def conversations_to_table(rows, schema: pa.Schema) -> pa.Table:
    conv_ids = []
    messages_col = []
    approx_tokens_col = []
    for row in rows:
        conv_ids.append(row["conversation_id"])
        msgs = row["messages"]
        roles = [m["role"] for m in msgs]
        contents = [m["content"] for m in msgs]
        msg_array = pa.StructArray.from_arrays(
            [pa.array(roles, type=pa.string()), pa.array(contents, type=pa.string())],
            fields=[schema.field("messages").type.value_field.field(i) for i in range(2)],
        )
        messages_col.append(msg_array)
        approx_tokens_col.append(row["approx_tokens"])
    table = pa.Table.from_arrays(
        [
            pa.array(conv_ids, type=pa.string()),
            pa.ListArray.from_arrays(
                offsets=pa.array(
                    [0]
                    + [
                        len(messages_col[i]) + (0 if i == 0 else sum(len(messages_col[j]) for j in range(i)))
                        for i in range(len(messages_col))
                    ],
                    type=pa.int32(),
                ),
                values=pa.concat_arrays(messages_col),
                type=schema.field("messages").type,
            ),
            pa.array(approx_tokens_col, type=pa.int64()),
        ],
        schema=schema,
    )
    return table


def conversations_to_table_simple(rows, schema: pa.Schema) -> pa.Table:
    conv_ids = []
    messages_lists = []
    approx_tokens_col = []
    for row in rows:
        conv_ids.append(row["conversation_id"])
        msgs = row["messages"]
        roles = [m["role"] for m in msgs]
        contents = [m["content"] for m in msgs]
        msg_structs = pa.StructArray.from_arrays(
            [pa.array(roles, type=pa.string()), pa.array(contents, type=pa.string())],
            fields=[
                pa.field("role", pa.string()),
                pa.field("content", pa.string()),
            ],
        )
        messages_lists.append(msg_structs)
        approx_tokens_col.append(row["approx_tokens"])
    list_values = pa.concat_arrays(messages_lists)
    offsets = [0]
    total = 0
    for arr in messages_lists:
        total += len(arr)
        offsets.append(total)
    list_array = pa.ListArray.from_arrays(
        offsets=pa.array(offsets, type=pa.int32()),
        values=list_values,
        type=schema.field("messages").type,
    )
    table = pa.Table.from_arrays(
        [
            pa.array(conv_ids, type=pa.string()),
            list_array,
            pa.array(approx_tokens_col, type=pa.int64()),
        ],
        schema=schema,
    )
    return table


def main():
    schema = build_arrow_schema()
    writer = None
    total_tokens = 0
    rows_buffer = []
    seed = 0

    if os.path.exists(OUTPUT_PATH):
        os.remove(OUTPUT_PATH)

    while total_tokens < TARGET_TOKENS:
        try:
            conv = generate_conversation(seed)
        except Exception:
            seed += 1
            continue

        messages = conv.get("messages", [])
        if not isinstance(messages, list) or len(messages) < 4:
            seed += 1
            continue

        approx_tokens = estimate_tokens(messages)
        if approx_tokens <= 0:
            seed += 1
            continue

        row = {
            "conversation_id": str(uuid.uuid4()),
            "messages": messages,
            "approx_tokens": approx_tokens,
        }
        rows_buffer.append(row)
        total_tokens += approx_tokens
        seed += 1

        if len(rows_buffer) >= BATCH_SIZE:
            table = conversations_to_table_simple(rows_buffer, schema)
            if writer is None:
                writer = pq.ParquetWriter(OUTPUT_PATH, schema=schema, compression="snappy")
            writer.write_table(table)
            rows_buffer = []
            print(f"Written batch, total approx tokens: {total_tokens}")

    if rows_buffer:
        table = conversations_to_table_simple(rows_buffer, schema)
        if writer is None:
            writer = pq.ParquetWriter(OUTPUT_PATH, schema=schema, compression="snappy")
        writer.write_table(table)
        rows_buffer = []

    if writer is not None:
        writer.close()
    print(f"Finished. Approx total tokens: {total_tokens}, file: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
