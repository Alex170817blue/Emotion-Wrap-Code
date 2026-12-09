
from collections import Counter
from datetime import timedelta
from typing import Iterable, Optional

from chat_parser import ChatMessage, parse_chat


WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


def temporal_analysis(
    file_path: Optional[str] = None,
    person_name: Optional[str] = None,
    messages: Optional[Iterable[ChatMessage]] = None,
):
    """
    Analizza l'attività temporale di una conversazione WhatsApp.

    Parametri:
        file_path: percorso del file WhatsApp.
        person_name: partecipante da analizzare (opzionale).
        messages: messaggi già caricati, per evitare di rileggere il file.

    È necessario fornire file_path oppure messages.
    """

    if messages is not None and file_path is not None:
        raise ValueError(
            "Fornire file_path oppure messages, non entrambi."
        )

    if messages is None:
        if file_path is None:
            raise ValueError(
                "È necessario specificare file_path oppure messages."
            )
        messages = parse_chat(file_path)

    # Esclude gli eventi di sistema.
    valid_messages = [
        message
        for message in messages
        if not message.is_system
    ]

    # Statistiche globali dei partecipanti.
    participant_comparison = Counter(
        message.sender
        for message in valid_messages
        if message.sender is not None
    )

    # Filtro facoltativo per partecipante.
    if person_name is not None:
        valid_messages = [
            message
            for message in valid_messages
            if message.sender == person_name
        ]

    messages_by_day = Counter()
    messages_by_month = Counter()
    messages_by_hour = Counter()
    messages_by_date = Counter()

    for message in valid_messages:
        timestamp = message.timestamp

        messages_by_day[timestamp.strftime("%A")] += 1
        messages_by_month[timestamp.strftime("%Y-%m")] += 1
        messages_by_hour[timestamp.hour] += 1
        messages_by_date[timestamp.date()] += 1

    total_messages = len(valid_messages)

    # Individua i picchi di attività.
    most_active_day = None
    if messages_by_day:
        most_active_day = {
            "day": max(
                messages_by_day,
                key=lambda day: (
                    messages_by_day[day],
                    -WEEKDAYS.index(day)
                )
            ),
            "count": max(messages_by_day.values()),
        }

    most_active_month = None
    if messages_by_month:
        month = max(
            messages_by_month,
            key=lambda item: (
                messages_by_month[item],
                item
            )
        )
        most_active_month = {
            "month": month,
            "count": messages_by_month[month],
        }

    most_active_hour = None
    if messages_by_hour:
        hour = max(
            messages_by_hour,
            key=lambda item: (
                messages_by_hour[item],
                -item
            )
        )
        most_active_hour = {
            "hour": hour,
            "count": messages_by_hour[hour],
        }

    # Andamento giornaliero: include anche i giorni senza messaggi.
    daily_trend = {}

    if messages_by_date:
        first_date = min(messages_by_date)
        last_date = max(messages_by_date)

        current_date = first_date

        while current_date <= last_date:
            daily_trend[str(current_date)] = (
                messages_by_date[current_date]
            )
            current_date += timedelta(days=1)

        calendar_days = (last_date - first_date).days + 1
        active_days = len(messages_by_date)

        daily_average = round(
            total_messages / calendar_days, 2
        )

        active_day_average = round(
            total_messages / active_days, 2
        )
    else:
        calendar_days = 0
        active_days = 0
        daily_average = 0
        active_day_average = 0

    # Converte le date in stringhe per facilitare
    # l'esportazione futura in JSON.
    daily_counts = {
        str(date): count
        for date, count in sorted(messages_by_date.items())
    }

    return {
        # Statistiche originali: mantenute.
        "by_day": messages_by_day,
        "by_month": messages_by_month,
        "by_hour": messages_by_hour,

        # Informazioni generali.
        "total_messages": total_messages,
        "participant": person_name,

        # Picchi di attività.
        "most_active_day": most_active_day,
        "most_active_month": most_active_month,
        "most_active_hour": most_active_hour,

        # Andamento temporale.
        "activity_trend": {
            "by_date": daily_trend,
            "by_month": dict(sorted(messages_by_month.items())),
        },

        # Medie e giorni attivi.
        "daily_average": daily_average,
        "active_day_average": active_day_average,
        "calendar_days": calendar_days,
        "active_days": active_days,

        # Confronto partecipanti.
        "participant_comparison": dict(
            participant_comparison.most_common()
        ),

        # Conteggio giornaliero senza giorni vuoti.
        "daily_counts": daily_counts,
    }
