def get_recent_chat_history(messages, limit=6):

    history = []

    recent_messages = messages[-limit:]

    for msg in recent_messages:

        role = msg["role"]
        content = msg["content"]

        history.append(
            f"{role.upper()}: {content}"
        )

    return "\n".join(history)