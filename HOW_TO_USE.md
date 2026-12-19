# Doc Studio — Simple Guide for Beginners

Welcome to **Doc Studio**. This guide explains how to use the app in plain English—**no coding or terminal knowledge needed.**

If you have ever made a video by jumping between five different AI chats (one for your outline, one for your script, one for maps, one for your thumbnail, and one for editing) and constantly copy-pasting your notes from chat to chat, **Doc Studio fixes that.**

Think of it like a small TV production team sitting around **one shared table** in your web browser.

---

## The Big Picture: How It Replaces Separate AI Chats

In normal AI chats (like opening 5 separate Gemini chats), **you** are the messenger. You have to remind every new chat what your video is about, what your style is, and what facts to avoid.

Doc Studio turns that into **one main manager**, **one shared notebook**, and **five specialists**:

* **The Main Manager (PM Orchestrator):** This is the only "boss" you talk to. You type a simple goal like *"Write the script for Scene 1,"* and it automatically picks the right specialist, gathers the right notes, checks their work, and brings the draft back to you.
* **The Shared Notebook (Shared Memory):** Every episode gets one shared brain. Your rules, outline, scenes, verified facts, and approved scripts all live here. Specialists automatically read **only the part they need**—you never have to copy-paste your outline into another chat again.
* **The Built-in Proofreader (Quality Check):** Before a draft reaches you, a checker reviews it automatically—making sure scripts match your target speaking length, thumbnails don't hide text behind YouTube's timestamp badge, and animation code doesn't have obvious typos.
* **You (The Director):** Nothing becomes official until you read it and click **Approve**.

### Meet Your 5 Specialists (Instead of 5 Separate Chats)

* **Story Outliner:** Turns your video idea into numbered scenes (S01, S02, S03...) that add up to your target video length, with hooks, visual ideas, and flags for facts that need checking.
* **Thumbnail Designer:** Plans clickable YouTube thumbnail concepts with short 2–4 word text, dark-navy layout directions, and safe placement (keeping the bottom-right corner clear of YouTube's video timer).
* **Script Writer:** Writes the exact word-for-word narration you will read into your microphone, timed to roughly **145 spoken words per minute**, plus visual cues and fact-check reminders.
* **Animation & Map Planner:** Takes a scene's script and visual cues and prepares step-by-step instructions plus starter Python code (using free tools) for maps and charts.
* **Editing Coach:** Gives bite-sized, step-by-step instructions for putting your voiceover, visuals, and music together in **DaVinci Resolve**.

---

## Starting the App (No Terminal Needed)

1. Go to your **Desktop** and double-click **Start Doc Studio.command**.
   * *First time only:* If macOS blocks it, right-click the file and choose **Open** once.

2. A small window opens in the background to wake up the app. **Leave it open (you can minimize it) while you work.**
3. Your web browser automatically opens to **Doc Studio — Mission Control** (at http://localhost:8501).
4. When you are done for the day, close the browser tab and close that small background window.

---

## Quick Tour of the Screen

### The Left Sidebar (Workspace)

* **Active Project:** Switch between episodes (for example, hormuz_pilot).
* **LLM Provider Mode:** Leave this on **auto**. The app automatically chooses a working AI service and switches to a backup if one is busy or hits a free usage limit.
* **Status Numbers:** Shows how many saved pieces (Active Artifacts), locked rules (Decisions), and drafts waiting for your review (Pending Review) exist in the current episode.
* If Embedded ever shows a smaller number than the total (for example 7/8), click **Reindex Missing Embeddings** so the search brain catches up.
* **➕ Create New Project:** Click here when you are ready to start a brand-new episode.

### The 5 Tabs Across the Top

| Tab Name | What You Do Here (In Plain English) |
| --- | --- |
| 📊 Overview & Pipeline | See your episode's to-do board, run multi-step batches automatically, and watch specialists hand work to each other in the Inter-Agent Message & Handoff Log. |
| ✅ Approval Queue | Read finished drafts waiting for you. Click Approve, Reset to Pending (try again), Revise with Feedback, or Reject. |
| 🚀 Run Single Task | Ask the Main Manager for one thing at a time (like an episode outline, a single scene fix, or a DaVinci editing step). |
| 🧠 Shared Memory | Your episode's Shared Notebook. Save rules the AI must obey, add verified sources/links, upload notes, and test what the AI remembers. |
| 📁 Agents & Deliverables | Meet your 5 specialists, preview saved files, and download your full ready-to-produce episode folder as a .zip file. |

---

## Real Walkthrough: Making the Strait of Hormuz Video

Here is how a real episode—"Why Pipelines Can't Save the World When the Strait of Hormuz Closes" (hormuz_pilot)—flows from an empty idea to a finished production pack, without jumping between random chats.

### Step 1: Set Up the One Main Episode

1. Open the left sidebar and expand **➕ Create New Project**.
2. Fill in the basics:
   * **Project ID:** hormuz_pilot (short lowercase name, no spaces)
   * **Episode Title:** Why Pipelines Can't Save the World When the Strait of Hormuz Closes
   * **Topic:** Geopolitical energy chokepoints and why overland oil pipelines cannot fully replace the Strait of Hormuz
   * **Objectives:** 16-minute documentary explaining sea routes vs. pipelines with clear maps
   * **Guidelines:** Use dark-navy maps (#0A1628). Keep visuals 1920x1080. Flag unverified statistics. Speaking pace is about 145 words per minute.

3. Click **Create Project**, then select hormuz_pilot in **Active Project**.

*What this replaced:* Repeating your channel style, video length, and tone in every single new chat.

### Step 2: Lock Your "Do Not Break" Rules (Shared Notebook)

Go to **🧠 Shared Memory** → **Locked Decisions & Verified Sources** → **Decisions**. Add rules you want **every** specialist to obey automatically.

Real examples from hormuz_pilot:

* **Scene:** GLOBAL | **Title:** No Cape of Good Hope bypass for Hormuz | **Rule:** If the Strait of Hormuz closes, ships trapped inside the Persian Gulf have no sea exit. Never claim they can sail around the Cape of Good Hope to escape it.
* **Scene:** GLOBAL | **Title:** No invented events or filler stats | **Rule:** Never make up historical events, dates, attack counts, or dollar losses just to fill time. Flag unverified claims clearly.
* **Scene:** GLOBAL | **Title:** Manim CE and map coordinate rules | **Rule:** Keep map backgrounds dark-navy (#0A1628), center the Strait of Hormuz accurately (around 56.4°E, 26.5°N), and use simple drawn shapes instead of missing image files.

Click **Add Locked Decision** for each one. Because the Scene is set to **GLOBAL**, **every** specialist working on **any** scene will now read those rules automatically.

### Step 3: Ask the Main Manager for the Outline (One Main Plan)

1. Go to **🚀 Run Single Task**.
2. Leave **Thread ID** as whatever is already filled in.
3. Set **Scene Filter** to **GLOBAL**.
4. In **Director Goal**, type something simple like:
   > Create a 6-scene documentary outline (16 minutes total) for "Why Pipelines Can't Save the World When the Strait of Hormuz Closes." Label scenes S01 through S06, add attention hooks and map ideas, and mark any claims that need fact-checking.

5. Click **🚀 Send to PM Orchestrator**.

**Behind the scenes:** The Main Manager hands this job to the **Story Outliner**, the Proofreader checks that the scenes add up to 16 minutes, and the finished outline lands in **✅ Approval Queue**.

6. Open **✅ Approval Queue** → **Paused Orchestrator Threads**, read the outline:
   * If you want changes, type plain-English feedback (for example, *"Make Scene 1 shorter and focus more on daily life"*) and click **✏️ Revise with Feedback**.
   * When you like it, click **✅ Approve Thread**.

**The magic moment:** The second you approve the outline, Doc Studio automatically slices it into **separate scene cards** inside the Shared Notebook: one overall map plus S01, S02, S03, S04, S05, and S06.

*What this replaced:* Copying Scene 1 out of an old chat and pasting it into a new chat every time you want to write or animate something.

### Step 4: Let Specialists Work Together Automatically (No Copy-Paste)

Instead of asking for the thumbnail, script, and animation one by one, go to **📊 Overview & Pipeline** → **Run / Resume YAML Pipeline**.

1. Choose a batch plan from **Pipeline Spec** (for example, hormuz_s01_handoff.yaml).
2. Keep **Parallel Workers** set to **2** (this avoids overloading free AI limits).
3. Click **▶ Run Pending Tasks in Pipeline**.

Watch what happens inside hormuz_s01_handoff.yaml:

* **Round 1 (Two specialists work at the same time):**
  * The **Thumbnail Designer** designs the main episode thumbnail (GLOBAL)—keeping the bottom-right corner clear for YouTube's timer.
  * The **Script Writer** writes Scene 1 (S01: *The Choke Point: Strait of Hormuz in One Minute*). Without you pasting anything, it automatically grabs **only S01** plus your **GLOBAL** rules (skipping S02–S06 so it stays focused), remembers **not** to mention the Cape of Good Hope bypass, and targets roughly 330–370 spoken words (about 150 seconds).

* **Round 2 (Automatic handoff):**
  * The moment the **Script Writer** finishes S01, Doc Studio **hands that script straight to the Animation & Map Planner**, which builds the visual plan and Python starter code matched to S01's exact story beats.

Scroll down to the **Inter-Agent Message & Handoff Log** to see every handoff in plain sight—just like checking a team group chat.

### Step 5: Review Like a Director

Go to **✅ Approval Queue** → **Pipeline Drafts Awaiting Sign-Off**. Every draft shows clear green/red checks before you spend time reading:

* **For scripts:** Check **Actual Spoken Words** and **Actual Read Time (145 wpm)** to be sure the length is honest, and scan **Fact-check flags** for any numbers needing proof.
* **For animations:** Look for the green **Python syntax valid** badge. If it shows a red warning, click **🔄 Reset to Pending** and re-run that step in Tab 1.
* **For thumbnails:** Check that the text is short (2–4 words) and easy to read on a phone.

When a draft looks right, click **✅ Approve**. If it misses the mark, click **❌ Reject** (add a quick note explaining why) or **🔄 Reset to Pending** to generate a fresh draft.

### Step 6: Fact-Check Before You Record

This is the most important human step in the whole process. AI writers love sounding confident—and sometimes invent numbers or dates just to hit a target word count.

Before recording your voiceover:

1. Find real numbers from trusted sources (such as official energy agencies like the EIA or IEA, or maritime reports).
2. Go to **🧠 Shared Memory** → **Research Sources**.
3. Paste the source title, link, and key fact, check **Verified primary source?**, and click **Add Source**.
4. Now when you run the next scene batches (like hormuz_s02_s03_batch.yaml), the Script Writer pulls your **real verified facts** instead of guessing.

### Step 7: Get Editing Help & Download Your Full Episode Pack

* **Need help in DaVinci Resolve?** Go to **🚀 Run Single Task**, pick the scene (for example S01), and ask: *"Give me the next simple DaVinci Resolve step to line up S01's voiceover with the map clip."* The **Editing Coach** answers with one manageable checklist.
* **Ready to produce?** Go to **📁 Agents & Deliverables**, click **📦 Build Episode Export Pack**, and then click **⬇️ Download Full Episode Pack (.zip)**.
* Leave **Include unapproved drafts** unchecked for your clean, final files (only check it if you want a sneak peek at drafts still under review).

Inside that .zip folder, you get everything neatly organized:

* **01_master_script.md** — Your full narration script with honest word counts and read times.
* **02_visual_cues.md** — Scene-by-scene map, chart, and visual directions.
* **03_animation_code/** — Standalone Python animation starter files (check them before running, as AI code can still reference placeholder files or need small visual tweaks).
* **04_thumbnail_brief.md** — Your approved thumbnail layout and text plan.
* **05_davinci_checklist.md** — A step-by-step editing checklist for DaVinci Resolve.
* **06_fact_check_audit.md** — Your safety gate! It says **NEEDS_VERIFICATION** as long as open [VERIFY] claims remain, and lists every single claim that still needs a real source before you hit Record.
* **export_manifest.json** — A quick count summary of everything in the pack.

---

## Simple Troubleshooting (No Coding Required)

* **The browser page didn't open or stopped responding:** Check that the small background window from Start Doc Studio.command is still open. If you closed it, double-click Start Doc Studio.command again.
* **A batch paused halfway or one task says failed:** Nothing is lost! Finished tasks stay saved. On **📊 Overview & Pipeline**, make sure **Retry failed** is checked and click **▶ Run Pending Tasks in Pipeline**—it skips everything that already succeeded and retries only the failed item.
* **Embedded is lower than total in the sidebar:** Click **Reindex Missing Embeddings** in the sidebar. (This happens if a note was added while the local helper app was asleep.)
* **A draft feels repetitive or goes off-track:** Add a short plain-English rule in **🧠 Shared Memory → Decisions** (set Scene to GLOBAL), then reject or reset the draft so the next run obeys it.
* **Want to peek at what a specialist actually reads before running a job?** On **🧠 Shared Memory**, pick a **Scene Scope** (like S01), type a quick question, and click **Search Memory**. You will see the exact mini-brief the AI receives—and the **Tokens Saved %** showing how much irrelevant clutter it ignored.
* **Starting Episode 2?** Just open **➕ Create New Project** in the sidebar and give it a new short ID (like malacca_ep2). All of hormuz_pilot's notes stay completely separate inside its own notebook!

---

## Golden Rules for Great Videos

1. **One episode = one project ID.** Never mix two videos in the same project notebook.
2. **Write global rules once.** Put style rules, facts to avoid, and tone preferences in **GLOBAL Decisions** right at the start.
3. **Run small batches (2 scenes at a time).** Smaller batches finish cleanly without bumping into free AI speed limits.
4. **Never skip 06_fact_check_audit.md.** Treat AI-written statistics as placeholders until you confirm them from a primary source.
5. **Test animation code visually before editing.** A green syntax check only means there are no spelling typos in the code—always preview the actual video clip to make sure maps, labels, and timing look right.

---

