from flask import Flask, request, jsonify
from datetime import date
import pandas as pd
from ai_scheduler_api import (
    load_schedule,
    interpret_intent,
    detect_over_under,
    generate_balance_suggestions,
    apply_transfer,
    extract_names_from_text,
    aggregate_for_name,
    weekly_range,
    monthly_range
)

app = Flask(__name__)

# ---------- Global variables ----------
last_suggestions = []

# ---------- Health check route ----------
@app.route('/', methods=['GET'])
def home():
    return jsonify({"status": "✅ Scheduler API running", 
                    "message": "Use POST /api/message with JSON {'message': 'your command'}"})

# ---------- Chat API ----------
@app.route('/api/message', methods=['POST'])
def chat_message():
    global last_suggestions

    df_schedule = load_schedule()  # refresh each request
    # Ensure Date column is datetime.date
    if "Date" in df_schedule.columns:
        df_schedule["Date"] = pd.to_datetime(df_schedule["Date"]).dt.date

    data = request.get_json()
    user_message = data.get('message', '').strip() if data else ''
    if not user_message:
        return jsonify({"response": "⚠️ No message received."})

    intent = interpret_intent(user_message)

    # Exit
    if intent == "exit":
        return jsonify({"response": "👋 Goodbye!"})

    # Show today's schedules
    elif intent == "all_today":
        today = date.today()
        if "Date" in df_schedule.columns:
            rows = df_schedule[df_schedule["Date"] == today]
            resp = rows.to_dict(orient='records')
        else:
            resp = df_schedule.to_dict(orient='records')
        return jsonify({"response": resp})

    # Overloaded staff
    elif intent == "overloaded":
        status = detect_over_under(df_schedule)
        overs = status[status["status"]=="overburden"]
        resp = overs.to_dict(orient='records') if not overs.empty else "✅ No overburdened employees."
        return jsonify({"response": resp})

    # Underworked staff
    elif intent == "underworked":
        status = detect_over_under(df_schedule)
        under = status[status["status"]=="underwork"]
        resp = under.to_dict(orient='records') if not under.empty else "✅ No underworked employees."
        return jsonify({"response": resp})

    # Balance suggestions
    elif intent == "balance":
        suggestions = generate_balance_suggestions(df_schedule)
        last_suggestions = suggestions
        if not suggestions:
            return jsonify({"response": "✅ No useful suggestions found."})
        resp = [{"Index": i,
                 "From": s["From"], 
                 "To": s["To"], 
                 "Shift": f"{s['Shift Start']}-{s['Shift End']}", 
                 "Confidence": s["Confidence (%)"]} 
                for i,s in enumerate(suggestions)]
        return jsonify({"response": resp})

    # Apply suggestion
    elif user_message.lower().startswith("apply suggestion"):
        parts = user_message.split()
        if len(parts) >= 3:
            key = parts[2]
        else:
            return jsonify({"response": "⚠️ Specify suggestion index or From-name."})
        selected = None
        if key.isdigit():
            idx = int(key)
            if 0 <= idx < len(last_suggestions):
                selected = last_suggestions[idx]
            else:
                return jsonify({"response": "⚠️ Invalid index."})
        else:
            for s in last_suggestions:
                if s["From"].lower() == key.lower():
                    selected = s
                    break
            if not selected:
                return jsonify({"response": "⚠️ Could not find suggestion for that name."})
        okflag,msg = apply_transfer(df_schedule, selected)
        if okflag:
            last_suggestions = []
            return jsonify({"response": f"✅ Applied suggestion. {msg}"})
        else:
            return jsonify({"response": f"❌ Failed: {msg}"})

    # Report (daily, weekly, monthly)
    elif "report" in user_message.lower():
        names = extract_names_from_text(user_message, df_schedule)
        if not names:
            return jsonify({"response": "⚠️ No employee name detected."})
        name = names[0]

        # Determine report period
        if "monthly" in user_message.lower():
            start, end = monthly_range()
        elif "daily" in user_message.lower() or "today" in user_message.lower():
            start = end = date.today()
        else:  # default weekly
            start, end = weekly_range()

        agg = aggregate_for_name(df_schedule, name, start_date=start.isoformat(), end_date=end.isoformat())
        return jsonify({"response": {
            "Name": name,
            "Period": f"{start} to {end}" if start != end else str(start),
            "Shifts": agg["shifts"],
            "Total Hours": agg["total_hours"],
            "Rows": agg["rows"].to_dict(orient='records')
        }})

    # Switch shift between employees
    elif intent == "switch":
        names = extract_names_from_text(user_message, df_schedule)
        if len(names) < 2:
            return jsonify({"response": "⚠️ Couldn't detect both names. Try: 'switch shift from Leena to Alice'"})
        from_emp, to_emp = names[0], names[1]
        if from_emp not in df_schedule["Name"].values or to_emp not in df_schedule["Name"].values:
            return jsonify({"response": "⚠️ One or both names not present in schedule."})
        suggestion = {"From": from_emp, "To": to_emp}
        okflag,msg = apply_transfer(df_schedule, suggestion)
        if okflag:
            return jsonify({"response": f"✅ Transferred shift from {from_emp} → {to_emp}. {msg}"})
        else:
            return jsonify({"response": f"❌ Could not transfer: {msg}"})

    # Unknown intent
    else:
        return jsonify({"response": 
            "🤖 I didn't understand. Try commands like:\n"
            "- Show all schedules today\n"
            "- Who's overloaded?\n"
            "- Who's underworked?\n"
            "- Balance suggestions\n"
            "- Apply suggestion 0\n"
            "- Show weekly/monthly report for <Name>\n"
            "- Switch shift from <Name> to <Name>\n"
            "- Exit"
        })

# ---------- Run app ----------
if __name__ == "__main__":
    app.run(debug=True)
