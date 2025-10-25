"""
Smart Conversational Scheduler (complete)
Features:
 - Load employee_schedule.csv (auto-fix 24:00 & overnight)
 - Support row-level Date shifts or aggregated Shifts/Week rows
 - Show all schedules today
 - Per-employee daily / weekly / monthly reports
 - Detect overburden / underwork (weekly window)
 - Generate balance suggestions with reasons & confidence
 - Apply suggestions or manual "switch shift from X to Y" (natural language)
 - Persist changes and archive snapshots
"""

import os
import shutil
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, date
from tabulate import tabulate
import random
import warnings
warnings.filterwarnings("ignore")




# NLP
try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
except Exception:
    nlp = None
from fuzzywuzzy import fuzz

# Config
DATA_FILE = r"E:\FarazAli\employee_schedule.csv"
ARCHIVE_DIR = os.path.join("schedules", "archive")
HOURS_PER_SHIFT = 8
MAX_WEEKLY_HOURS = 40
MIN_WEEKLY_HOURS = 20

os.makedirs(ARCHIVE_DIR, exist_ok=True)

# ---------- Utilities ----------
def safe_read_csv(path=DATA_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Put your schedule CSV in project folder.")
    # read flexible CSV (comma or tab)
    text = open(path, "r", encoding="utf-8").read()
    sep = "\t" if "\t" in text.splitlines()[0] else ","
    df = pd.read_csv(path, sep=sep)
    return df

def save_and_archive(df):
    df.to_csv(DATA_FILE, index=False)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_path = os.path.join(ARCHIVE_DIR, f"snapshot_{ts}.csv")
    df.to_csv(archive_path, index=False)
    print(f"✅ Data saved to {DATA_FILE} and archived snapshot: {archive_path}")

def normalize_time_str(s):
    """Fix '24:00' -> '00:00' and ensure string format HH:MM."""
    if pd.isna(s):
        return s
    s = str(s).strip()
    if s == "24:00":
        return "00:00"
    # keep as-is if in HH:MM; if missing seconds etc. try to trim
    if len(s.split(":")) >= 2:
        hh = s.split(":")[0].zfill(2)
        mm = s.split(":")[1].zfill(2)
        return f"{hh}:{mm}"
    return s

def parse_time_to_float(t):
    """HH:MM -> hours float. returns None if not parseable."""
    t = normalize_time_str(t)
    if pd.isna(t):
        return None
    try:
        hh, mm = t.split(":")
        hh = int(hh) % 24
        mm = int(mm)
        return hh + mm/60.0
    except:
        return None

def hours_between(start, end):
    s = parse_time_to_float(start)
    e = parse_time_to_float(end)
    if s is None or e is None:
        return HOURS_PER_SHIFT
    if e <= s:
        e += 24
    return round(e - s, 2)

def ensure_date_col(df):
    """If Date column exists but not datetime, convert; else keep."""
    if "Date" in df.columns:
        try:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.date
        except:
            df["Date"] = pd.to_datetime(df["Date"].astype(str), errors="coerce").dt.date
    return df

# ---------- Load & prepare schedule ----------
def load_schedule():
    df = safe_read_csv()
    # Standardize column names (strip)
    df.columns = [c.strip() for c in df.columns]
    # Normalize time strings
    if "Shift Start" in df.columns:
        df["Shift Start"] = df["Shift Start"].astype(str).apply(normalize_time_str)
    if "Shift End" in df.columns:
        df["Shift End"] = df["Shift End"].astype(str).apply(normalize_time_str)

    # If Date col exists, convert to date
    df = ensure_date_col(df)

    # If there are per-row 'Hours' compute, else compute from start/end
    if "Hours" not in df.columns:
        if ("Shift Start" in df.columns) and ("Shift End" in df.columns):
            df["Hours"] = df.apply(lambda r: hours_between(r["Shift Start"], r["Shift End"]), axis=1)
        else:
            df["Hours"] = HOURS_PER_SHIFT

    # Ensure numeric Shifts/Week exists; if not, estimate by grouping if per-date rows present
    if "Shifts/Week" not in df.columns:
        # If data has Date per row, estimate shifts per week by counting rows per name in last 7 days
        if "Date" in df.columns:
            last7 = pd.Timestamp(date.today()) - pd.Timedelta(days=6)
            counts = df[df["Date"] >= last7.date()].groupby("Name").size().to_dict()
            df["Shifts/Week"] = df["Name"].map(lambda n: int(counts.get(n, 0)))
        else:
            df["Shifts/Week"] = 0

    # Compute Total Hours weekly estimate if not present
    if "Total Hours" not in df.columns:
        df["Total Hours"] = df["Hours"] * df["Shifts/Week"]

    # Ensure City and Name exist
    if "Name" not in df.columns or "City" not in df.columns:
        raise ValueError("CSV must include at least 'Name' and 'City' columns.")

    return df

# ---------- Aggregations ----------
def aggregate_for_name(df, name, start_date=None, end_date=None):
    d = df.copy()
    if "Date" in d.columns and start_date:
        d = d[d["Date"] >= pd.to_datetime(start_date).date()]
    if "Date" in d.columns and end_date:
        d = d[d["Date"] <= pd.to_datetime(end_date).date()]
    d = d[d["Name"].str.lower() == name.lower()]
    total_hours = d["Hours"].sum()
    shifts = len(d) if "Date" in d.columns else int(d["Shifts/Week"].iloc[0]) if not d.empty else 0
    return {"rows": d, "total_hours": float(total_hours), "shifts": int(shifts)}

def weekly_range(target_date=None):
    if target_date is None:
        target_date = date.today()
    else:
        target_date = pd.to_datetime(target_date).date()
    start = target_date - timedelta(days=target_date.weekday())
    end = start + timedelta(days=6)
    return start, end

def monthly_range(target_date=None):
    if target_date is None:
        target_date = date.today()
    else:
        target_date = pd.to_datetime(target_date).date()
    start = target_date.replace(day=1)
    if target_date.month == 12:
        end = target_date.replace(day=31)
    else:
        next_month = (pd.to_datetime(target_date) + pd.DateOffset(months=1)).date()
        end = (pd.to_datetime(next_month) - pd.DateOffset(days=1)).date()
    return start, end

# ---------- Overload/Underwork detection using last 7 days ----------
def detect_over_under(df):
    # If Date available, use last 7 days; else use current Totals
    if "Date" in df.columns and df["Date"].notna().any():
        last7 = pd.Timestamp(date.today()) - pd.Timedelta(days=6)
        recent = df[df["Date"] >= last7.date()]
        grp = recent.groupby("Name").agg(total_hours=("Hours","sum"), shifts=("Date","count")).reset_index()
    else:
        grp = df.groupby("Name").agg(total_hours=("Total Hours","sum"), shifts=("Shifts/Week","sum")).reset_index()
    grp["status"] = grp["total_hours"].apply(lambda h: "overburden" if h >= MAX_WEEKLY_HOURS else ("underwork" if h <= MIN_WEEKLY_HOURS else "normal"))
    return grp.sort_values("total_hours", ascending=False)

# ---------- Suggest Balancing (explainable) ----------
def generate_balance_suggestions(df):
    suggestions = []
    status = detect_over_under(df)
    over = status[status["status"] == "overburden"]
    under = status[status["status"] == "underwork"]
    # Use today's rows for candidate shifts (if available)
    today = date.today()
    todays = df[df["Date"] == today] if "Date" in df.columns else pd.DataFrame()
    # For each overburden -> try find underworked in same city and non-overlapping
    for _, o in over.iterrows():
        name_o = o["Name"]
        # find city of over person preferably from today's rows, else from df
        city_o = (todays[todays["Name"]==name_o]["City"].iloc[0] if (not todays.empty and name_o in todays["Name"].values)
                  else (df[df["Name"]==name_o]["City"].iloc[0] if name_o in df["Name"].values else None))
        if city_o is None:
            continue
        # candidate underworked persons in same city
        under_in_city = under.merge(df[["Name","City"]].drop_duplicates(), on="Name", how="left")
        under_in_city = under_in_city[under_in_city["City"].str.lower() == city_o.lower()]
        for _, u in under_in_city.iterrows():
            name_u = u["Name"]
            # find a shift row from over person that could be moved
            candidate_shifts = todays[todays["Name"]==name_o] if not todays.empty else pd.DataFrame()
            # fallback: use any row in df with Name==o
            if candidate_shifts.empty:
                candidate_shifts = df[df["Name"]==name_o]
            # iterate shifts and check non-overlap and weekly hours projection
            for _, shift_row in candidate_shifts.iterrows():
                # find under's today's shifts to see overlap
                under_shifts_today = todays[todays["Name"]==name_u] if not todays.empty else pd.DataFrame()
                overlap = False
                for _, us in under_shifts_today.iterrows():
                    if shifts_overlap(shift_row.get("Shift Start"), shift_row.get("Shift End"),
                                      us.get("Shift Start"), us.get("Shift End")):
                        overlap = True
                        break
                if overlap:
                    continue
                # projected hours
                ag = aggregate_for_name(df, name_u, start_date=(today - timedelta(days=6)).isoformat(), end_date=today.isoformat())
                projected = ag["total_hours"] + shift_row.get("Hours", HOURS_PER_SHIFT)
                if projected > MAX_WEEKLY_HOURS:
                    continue
                # build reason & confidence
                reason = (f"{name_o} has {o['total_hours']} hrs (last 7 days) while {name_u} has {u['total_hours']} hrs. "
                          f"Both based in {city_o}. Shift on {shift_row.get('Date', today)} {shift_row.get('Shift Start')}–{shift_row.get('Shift End')} "
                          f"({shift_row.get('Hours',HOURS_PER_SHIFT)} hrs) doesn't overlap with {name_u}'s today shifts; assigning keeps {name_u} ≤ {MAX_WEEKLY_HOURS} hrs.")
                confidence = min(98, 75 + int((o["total_hours"] - u["total_hours"]) / 2))
                suggestions.append({
                    "From": name_o, "To": name_u, "City": city_o,
                    "Date": str(shift_row.get("Date", today)),
                    "Shift Start": shift_row.get("Shift Start"), "Shift End": shift_row.get("Shift End"),
                    "Hours": shift_row.get("Hours",HOURS_PER_SHIFT),
                    "Reason": reason, "Confidence (%)": confidence
                })
                break  # one candidate shift per under-person
    # sort by confidence
    suggestions = sorted(suggestions, key=lambda x: x["Confidence (%)"], reverse=True)
    return suggestions

# ---------- helper to check shift overlap ----------
def shifts_overlap(s1_start, s1_end, s2_start, s2_end):
    a = parse_time_float(s1_start); b = parse_time_float(s1_end)
    c = parse_time_float(s2_start); d = parse_time_float(s2_end)
    if None in (a,b,c,d):
        return False
    if b <= a: b += 24
    if d <= c: d += 24
    return not (b <= c or d <= a)

def parse_time_float(t):
    if pd.isna(t): return None
    t = normalize_time_str(t)
    try:
        hh, mm = t.split(":")
        return int(hh) % 24 + int(mm)/60.0
    except:
        return None

# ---------- Apply suggestion (shift row reassignment or adjust counts) ----------
def apply_transfer(df, suggestion):
    # Try to find exact row (From person, Date, Shift Start/End)
    date_val = suggestion.get("Date")
    if date_val:
        try:
            date_val_parsed = pd.to_datetime(date_val).date()
        except:
            date_val_parsed = date.today()
    else:
        date_val_parsed = None

    mask = pd.Series([False]*len(df))
    if date_val_parsed and "Date" in df.columns:
        mask = (df["Name"] == suggestion["From"]) & (df["Date"] == date_val_parsed) & (df["Shift Start"] == suggestion["Shift Start"]) & (df["Shift End"] == suggestion["Shift End"])
    else:
        # fallback: any row for From
        mask = (df["Name"] == suggestion["From"])

    if mask.sum() == 0:
        # fallback to adjusting Shifts/Week counts if present
        if "Shifts/Week" in df.columns:
            # decrement one shift for From (all rows matching name)
            df.loc[df["Name"] == suggestion["From"], "Shifts/Week"] = df.loc[df["Name"] == suggestion["From"], "Shifts/Week"].apply(lambda v: max(0, int(v)-1))
            df.loc[df["Name"] == suggestion["To"], "Shifts/Week"] = df.loc[df["Name"] == suggestion["To"], "Shifts/Week"].apply(lambda v: int(v)+1)
            # update Total Hours if exists
            if "Total Hours" in df.columns:
                df.loc[df["Name"] == suggestion["From"], "Total Hours"] = df.loc[df["Name"] == suggestion["From"], "Shifts/Week"] * df.loc[df["Name"] == suggestion["From"], "Hours"]
                df.loc[df["Name"] == suggestion["To"], "Total Hours"] = df.loc[df["Name"] == suggestion["To"], "Shifts/Week"] * df.loc[df["Name"] == suggestion["To"], "Hours"]
            save_and_archive(df)
            return True, "Adjusted Shifts/Week counts (no exact daily row found)."
        return False, "No matching shift row found and no Shifts/Week to adjust."
    # reassign name on the shift row(s)
    df.loc[mask, "Name"] = suggestion["To"]
    # adjust Shifts/Week counts if present
    if "Shifts/Week" in df.columns:
        df.loc[df["Name"] == suggestion["To"], "Shifts/Week"] = df.loc[df["Name"] == suggestion["To"], "Shifts/Week"].fillna(0).astype(int) + 1
        # decrement for from - careful: after reassign the masked rows now show To, so decrement any other row for From
        # best-effort decrement: find any row belonging to From and decrement
        # (This area depends on your data granularity; keep simple)
        # Recompute totals if Total Hours present:
        if "Hours" in df.columns:
            totals = df.groupby("Name")["Hours"].sum().to_dict()
            df["Total Hours"] = df["Name"].map(lambda n: totals.get(n, 0))
    save_and_archive(df)
    return True, "Shift row reassigned and saved."

# ---------- Name extraction (spaCy + fuzzy fallback) ----------
def extract_names_from_text(text, df):
    names = []
    if nlp:
        doc = nlp(text)
        names = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
    # fallback fuzzy matching: find known names with decent score
    if not names:
        candidates = df["Name"].unique().tolist()
        best = None; best_score = 0
        for c in candidates:
            score = fuzz.partial_ratio(text.lower(), c.lower())
            if score > best_score and score >= 60:
                best_score = score; best = c
        if best:
            names = [best]
    return names

# ---------- Conversational intents ----------
def interpret_intent(text):
    t = text.lower()
    if any(k in t for k in ["all schedules", "schedules today", "show all", "today's schedule", "show today"]):
        return "all_today"
    if any(k in t for k in ["who is overloaded", "overloaded", "overburden", "who's overloaded", "who is overburdened"]):
        return "overloaded"
    if any(k in t for k in ["underwork", "underworked", "who is underworked", "free staff"]):
        return "underworked"
    if any(k in t for k in ["balance suggestions", "balance", "suggest", "rebalance", "re-balance"]):
        return "balance"
    if any(k in t for k in ["switch shift", "transfer shift", "move shift", "switch from", "transfer from"]):
        return "switch"
    if any(k in t for k in ["show report", "report for", "monthly report", "weekly report", "daily report", "show report of"]):
        return "report"
    if any(k in t for k in ["exit","quit","bye"]):
        return "exit"
    return "unknown"

# ---------- Printing helpers ----------
def print_df(df, cols=None, title=None):
    if title:
        print("\n" + title)
    if df is None or df.empty:
        print("No results.")
        return
    if cols:
        print(tabulate(df[cols], headers=cols, tablefmt="fancy_grid", showindex=False))
    else:
        print(tabulate(df, headers='keys', tablefmt="fancy_grid", showindex=False))


# ------------------ Intent Detection Functions ------------------

import re

def detect_intent(message: str) -> str:
    """
    Detect basic intent from natural language message.
    Returns one of: all_today, overloaded, underwork, balance, report, switch
    """
    msg = message.lower().strip()

    if any(k in msg for k in ["today", "all schedules", "show today"]):
        return "all_today"
    elif any(k in msg for k in ["overload", "overloaded", "who is overloaded"]):
        return "overloaded"
    elif any(k in msg for k in ["underwork", "underworked", "who is underworked"]):
        return "underwork"
    elif any(k in msg for k in ["balance", "balance workload", "balance workloads"]):
        return "balance"
    elif any(k in msg for k in ["report", "show report", "weekly report"]):
        return "report"
    elif "switch" in msg or "transfer" in msg:
        return "switch"
    else:
        return "unknown"

def extract_name(message: str) -> str:
    """
    Try to extract a person's name from the message.
    Assumes name is capitalized or appears after 'for' or 'of'.
    """
    match = re.search(r"(?:for|of)\s+([A-Z][a-z]+)", message)
    if match:
        return match.group(1)
    # fallback: try first capitalized word
    match2 = re.search(r"\b([A-Z][a-z]+)\b", message)
    if match2:
        return match2.group(1)
 
    return ""

def workload_summary(df):
    """
    Returns tuple: (normal, overloaded, underworked)
    Expects df with 'Total Hours' or computes via detect_over_under.
    """
    status = detect_over_under(df)
    normal = status[status["status"] == "normal"]
    overloaded = status[status["status"] == "overburden"]
    underworked = status[status["status"] == "underwork"]
    return normal, overloaded, underworked

# ---------- Conversational loop ----------
def conversational_loop():
    print("🤖 Smart Conversational Scheduler — Ready")
    print("Try: 'Show all schedules today', 'Who's overloaded?', 'switch shift from Leena to Alice', 'balance suggestions', 'show weekly report for Leena', 'exit'\n")

    df = load_schedule()
    # Archive today's snapshot on start
    save_and_archive(df)

    last_suggestions = []

    while True:
        user = input("🗣 You: ").strip()
        if not user:
            continue
        intent = interpret_intent(user)

        if intent == "exit":
            print("👋 Goodbye!")
            break

        if intent == "all_today":
            df = load_schedule()
            if "Date" in df.columns:
                today = date.today()
                rows = df[df["Date"] == today]
                print_df(rows, title=f"📅 All schedules for {today}")
            else:
                print_df(df, title="📅 All schedule rows (no Date column present)")

        elif intent == "overloaded":
            df = load_schedule()
            st = detect_over_under(df)
            print_df(st, title="⚠️ Overload/Underwork status (last 7 days)")
            overs = st[st["status"]=="overburden"]
            if not overs.empty:
                print_df(overs, title="🔴 Overburdened employees")
            else:
                print("✅ No overburdened employees detected.")

        elif intent == "underworked":
            df = load_schedule()
            st = detect_over_under(df)
            under = st[st["status"]=="underwork"]
            if under.empty:
                print("✅ No underworked employees detected.")
            else:
                print_df(under, title="🟢 Underworked employees")

        elif intent == "report":
            df = load_schedule()
            names = extract_names_from_text(user, df)
            if not names:
                name = input("Enter employee name: ").strip()
            else:
                name = names[0]
            # determine period
            if "monthly" in user.lower():
                start,end = monthly_range(date.today())
                period_label = f"{start} to {end}"
                agg = aggregate_for_name(df, name, start_date=start.isoformat(), end_date=end.isoformat())
            elif "daily" in user.lower() or "today" in user.lower():
                start = date.today()
                period_label = str(start)
                agg = aggregate_for_name(df, name, start_date=start.isoformat(), end_date=start.isoformat())
            else:
                # default weekly
                s,e = weekly_range(date.today())
                period_label = f"{s} to {e}"
                agg = aggregate_for_name(df, name, start_date=s.isoformat(), end_date=e.isoformat())
            print(f"\n📋 Report for {name} ({period_label})")
            print(f"Shifts: {agg['shifts']} | Hours: {agg['total_hours']:.1f}")
            if not agg["rows"].empty:
                print_df(agg["rows"])
            if agg["total_hours"] >= MAX_WEEKLY_HOURS:
                print("⚠️ Overburdened.")
            elif agg["total_hours"] <= MIN_WEEKLY_HOURS:
                print("🟢 Underworked.")
            else:
                print("✅ Load within range.")

        elif intent == "balance":
            df = load_schedule()
            suggestions = generate_balance_suggestions(df)
            last_suggestions = suggestions
            if not suggestions:
                print("✅ No useful suggestions found.")
                continue
            sug_df = pd.DataFrame(suggestions)
            display_cols = ["From","To","City","Date","Shift Start","Shift End","Hours","Confidence (%)"]
            print("\n📋 Suggestions:")
            print(tabulate(sug_df[display_cols], headers=display_cols, tablefmt="fancy_grid", showindex=True))
            print("\nReasons:")
            for i,s in enumerate(suggestions):
                print(f"[{i}] {s['Reason']} (Conf {s['Confidence (%)']}%)\n")
            print("To apply: type 'apply suggestion <index>' or 'apply suggestion <FromName>'")

        elif user.lower().startswith("apply suggestion"):
            df = load_schedule()
            parts = user.split()
            if len(parts) >= 3:
                key = parts[2]
            else:
                key = input("Which suggestion index or From-name? ").strip()
            if not last_suggestions:
                print("❌ No cached suggestions. Ask for 'balance suggestions' first.")
                continue
            selected = None
            if key.isdigit():
                idx = int(key)
                if 0 <= idx < len(last_suggestions):
                    selected = last_suggestions[idx]
                else:
                    print("⚠️ Invalid index.")
                    continue
            else:
                for s in last_suggestions:
                    if s["From"].lower() == key.lower():
                        selected = s; break
                if not selected:
                    print("⚠️ Could not find suggestion for that name.")
                    continue
            print("Confirm apply:", selected["From"], "→", selected["To"], selected["Date"], selected["Shift Start"], "-", selected["Shift End"])
            ok = input("Type 'yes' to confirm: ").strip().lower()
            if ok in ("yes","y"):
                okflag,msg = apply_transfer(df, selected)
                if okflag:
                    print("✅ Applied:", msg)
                    last_suggestions = []
                else:
                    print("❌ Failed:", msg)
            else:
                print("Cancelled.")

        elif intent == "switch":
            # parse two names
            df = load_schedule()
            names = []
            if nlp:
                doc = nlp(user)
                names = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
            if len(names) < 2:
                # fallback fuzzy match two names in text
                # try to find pattern 'from NAME to NAME' or two capitalized tokens
                tokens = user.replace("->"," to ").replace("→"," to ").split()
                # attempt fuzzy against known names
                known = df["Name"].unique().tolist()
                found = []
                for token in tokens:
                    for k in known:
                        if fuzz.partial_ratio(token.lower(), k.lower()) > 80 and k not in found:
                            found.append(k)
                names = found
            if len(names) >= 2:
                from_emp, to_emp = names[0], names[1]
                # guard checks
                if from_emp not in df["Name"].values or to_emp not in df["Name"].values:
                    print("⚠️ One or both names not present in schedule.")
                    continue
                # apply simple transfer: try reassign a today's shift row first
                suggestion = {"From": from_emp, "To": to_emp}
                okflag,msg = apply_transfer(df, suggestion)
                if okflag:
                    print(f"✅ Transferred shift from {from_emp} → {to_emp}. {msg}")
                else:
                    print("❌ Could not transfer:", msg)
            else:
                print("⚠️ Couldn't detect both names. Try: 'switch shift from Leena to Alice'")

        else:
            print("🤖 I didn't get that. Try examples:")
            print(" - Show all schedules today")
            print(" - Who's overloaded?")
            print(" - Show weekly report for Leena")
            print(" - Balance suggestions")
            print(" - Switch shift from Leena to Alice")
            print(" - Apply suggestion 0")
            print(" - Exit")

# Run
if __name__ == "__main__":
    conversational_loop()


