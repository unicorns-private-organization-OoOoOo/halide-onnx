-- Brightness review mpv script: preference A/B pass and per-candidate critic pass.
-- Session comes from $BRIGHT_SESSION JSON written by brightness_review.py.
-- Python holds the ratings lock for the whole mpv subprocess. Lua appends
-- directly to session.preference_log / session.critic_log per explicit
-- verdict/decision (append + flush + close each row); result.json carries
-- only a {status="complete"|"abort"} marker. Never recover labels from temps.
-- Preference: Tab/1/2 switch (sync time/pause), a/b choose, s same, x skip,
-- q/Escape abort. Choice saved only on explicit terminal submission, and only
-- after both playlist entries loaded (visited); skip exempt.
-- Critic: 1..N/arrows switch, a usable, r reject, u uncertain, s skipped,
-- i structured issue entry via mp.input, x clears DRAFT (dirty until resubmit),
-- Enter finishes shot only when every candidate terminal and no dirty drafts.
-- While an mp.input prompt is open our forced bindings are removed and re-added
-- on close; chained prompts are scheduled from closed via mp.add_timeout(0,...).
local utils = require "mp.utils"

local session_path = os.getenv("BRIGHT_SESSION")
if not session_path then return end
local fh = io.open(session_path, "r")
if not fh then mp.msg.error("brightness: cannot read session"); return end
local session = utils.parse_json(fh:read("*a"))
fh:close()
if not session then return end

local input_mod = nil
pcall(function() input_mod = require("mp.input") end)

local started = mp.get_time()
local cur = session.start_index or 0
local pending = nil
local frame_ready = false
local decided = false
local visited = {}
local prompt_open = false

local function append_row(path, obj)
    local out = io.open(path, "a")
    if not out then mp.osd_message("append failed: " .. tostring(path), 2); return false end
    local written = out:write(utils.format_json(obj) .. "\n")
    local flushed = out:flush()
    local closed = out:close()
    return written ~= nil and flushed ~= nil and closed ~= nil
end

local function write_marker(status)
    local tmp = session.result_path .. ".tmp"
    local out = io.open(tmp, "w")
    if not out then return false end
    local written = out:write(utils.format_json({ status = status }))
    local closed = out:close()
    if not written or not closed then return false end
    local ok, err = os.rename(tmp, session.result_path)
    if not ok then mp.msg.error("brightness: rename failed: " .. tostring(err)); return false end
    return true
end

local our_bindings = {}
local bindings_active = true
local function add_ours(key, name, fn, opts)
    mp.add_forced_key_binding(key, name, fn, opts)
    our_bindings[#our_bindings + 1] = { key = key, name = name, fn = fn, opts = opts }
end
local function set_bindings(on)
    if on == bindings_active then return end
    bindings_active = on
    if on then
        for _, b in ipairs(our_bindings) do
            mp.add_forced_key_binding(b.key, b.name, b.fn, b.opts)
        end
    else
        for _, b in ipairs(our_bindings) do
            mp.remove_key_binding(b.name)
        end
    end
end

local function switch_to(n, count)
    if decided or prompt_open or not frame_ready or pending ~= nil then return end
    if type(n) ~= "number" or n % 1 ~= 0 or n < 0 or n >= count or n == cur then return end
    local time = math.max(0, mp.get_property_number("time-pos", 0))
    local duration = mp.get_property_number("duration", 0)
    local fps = mp.get_property_number("container-fps", 0)
    if duration > 0 then
        time = math.min(time, math.max(0, duration - (fps > 0 and 1 / fps or 0.001)))
    end
    pending = { time = time, pause = mp.get_property_bool("pause", false), target = n }
    frame_ready = false
    mp.set_property_bool("pause", true)
    mp.set_property_number("playlist-pos", n)
end

mp.add_hook("on_load", 50, function()
    if pending == nil then return end
    local ok, err = mp.set_property("file-local-options/start", string.format("%.9f", pending.time))
    if ok then ok, err = mp.set_property("file-local-options/hr-seek", "yes") end
    if ok then ok, err = mp.set_property("file-local-options/pause", "yes") end
    if not ok then
        mp.msg.error("Cannot prepare comparison at the saved frame: " .. tostring(err))
        mp.commandv("quit", "2")
    end
end)

mp.register_event("start-file", function() frame_ready = false end)

mp.register_event("end-file", function(event)
    if event.reason == "error" then
        pending = nil
        frame_ready = false
        mp.msg.error("Cannot load comparison clip")
        mp.commandv("quit", "2")
    end
end)

local function playback_ready()
    local pos = mp.get_property_number("playlist-pos", -1)
    if pos < 0 or (pending ~= nil and pos ~= pending.target) then return false end
    if pending ~= nil then
        local paused = pending.pause
        local ok, err = mp.set_property("file-local-options/start", "none")
        if not ok then
            mp.msg.error("Cannot restore full-clip looping: " .. tostring(err))
            mp.commandv("quit", "2")
            return false
        end
        pending = nil
        mp.set_property_bool("pause", paused)
    end
    cur = pos
    visited[pos] = true
    frame_ready = true
    return true
end

if session.mode == "preference" then
    local A, B = session.A, session.B
    local function osd()
        mp.osd_message(session.shot_id .. " / " .. session.trial_id .. " - version " .. (cur == 0 and "A" or "B") ..
            "\nTab or 1/2: compare | Space: pause\na/b: prefer | s: same | x: skip | q: stop", 3600)
    end
    local function decide(choice)
        if decided or prompt_open or pending ~= nil then return end
        if choice ~= "A" and choice ~= "B" and choice ~= "same" and choice ~= "skip" then return end
        if choice ~= "skip" and (not frame_ready or not (visited[0] and visited[1])) then
            mp.osd_message("View both A and B before choosing", 2)
            mp.add_timeout(2, osd)
            return
        end
        local v = {}
        for k in pairs(visited) do v[#v + 1] = k == 0 and A or B end
        table.sort(v)
        local rec = { schema = 1, manifest_sha256 = session.manifest_sha256, phase = "preference",
            trial_id = session.trial_id, shot_id = session.shot_id, choice = choice,
            A = A, B = B, start_index = session.start_index, visited = v,
            elapsed_seconds = mp.get_time() - started }
        decided = true
        if session.preference_log and append_row(session.preference_log, rec) then
            if write_marker("complete") then mp.command("quit"); return end
        else mp.osd_message("write failed", 2) end
        decided = false
    end
    local function abort()
        if decided or prompt_open then return end
        write_marker("abort")
        mp.command("quit")
    end
    mp.register_event("playback-restart", function()
        if playback_ready() then osd() end
    end)
    local function guard(fn) return function() if not prompt_open and pending == nil then fn() end end end
    add_ours("TAB", "bright-toggle", guard(function() switch_to(1 - cur, 2) end))
    add_ours("1", "bright-s1", guard(function() switch_to(0, 2) end))
    add_ours("2", "bright-s2", guard(function() switch_to(1, 2) end))
    add_ours("a", "bright-a", guard(function() decide("A") end))
    add_ours("b", "bright-b", guard(function() decide("B") end))
    add_ours("s", "bright-same", guard(function() decide("same") end))
    add_ours("x", "bright-skip", guard(function() decide("skip") end))
    add_ours("q", "bright-q", guard(abort))
    add_ours("ESC", "bright-esc", guard(abort))
    mp.register_script_message("bright-choice", function(c) decide(c) end)
    mp.register_script_message("bright-side", function(n)
        n = tonumber(n); if n == 1 or n == 2 then switch_to(n - 1, 2) end
    end)
    return
end

local cands = session.candidates or {}
local count = #cands
local issues_spec = session.issues or {}
local verdicts = {}
local drafts = {}
local dirty = {}
local function copy_issues(source)
    local result = {}
    for i, issue in ipairs(source) do
        result[i] = { kind = issue.kind, direction = issue.direction, note = issue.note }
    end
    return result
end
for i = 1, count do drafts[i] = { issues = {} }; dirty[i] = false end
if session.saved then
    for i, cid in ipairs(cands) do
        local s = session.saved[cid]
        if type(s) == "table" then
            verdicts[i] = { verdict = s.verdict, issues = copy_issues(s.issues) }
            drafts[i].issues = copy_issues(s.issues)
        end
    end
end

local function osd()
    local msg = string.format("%s [%d/%d] %s issues:%d%s",
        tostring(cands[cur + 1]), cur + 1, count,
        verdicts[cur + 1] and verdicts[cur + 1].verdict or "unreviewed",
        #(drafts[cur + 1].issues), dirty[cur + 1] and " DIRTY" or "")
    if prompt_open then return end
    mp.osd_message(session.shot_id .. " / " .. msg ..
        "\n1-" .. tostring(count) .. "/arrows: compare | Space: pause | i: add issue | x: clear issues" ..
        "\na: usable | r: reject | u: uncertain | s: skip | Enter: next shot | q: stop", 3600)
end

local function save_verdict(idx, verdict)
    if prompt_open or pending ~= nil or decided or not frame_ready or not visited[cur] then return end
    if verdict ~= "usable" and verdict ~= "reject" and verdict ~= "uncertain" and verdict ~= "skipped" then return end
    if idx < 1 or idx > count then return end
    if idx ~= cur + 1 then return end
    local rec = { schema = 1, manifest_sha256 = session.manifest_sha256, phase = "critic",
        shot_id = session.shot_id, candidate_id = cands[idx], verdict = verdict,
        issues = drafts[idx].issues, elapsed_seconds = mp.get_time() - started }
    if session.critic_log and append_row(session.critic_log, rec) then
        verdicts[idx] = { verdict = verdict, issues = copy_issues(drafts[idx].issues) }
        dirty[idx] = false
        osd()
    else mp.osd_message("append failed; verdict NOT saved", 3) end
end

local function finish()
    if decided or prompt_open or pending ~= nil then return end
    for i = 1, count do
        if not verdicts[i] then
            mp.osd_message("Candidate " .. tostring(cands[i]) .. " is still unreviewed", 2)
            mp.add_timeout(2, osd)
            return
        end
        if dirty[i] then
            mp.osd_message("Save the edited issues with an explicit verdict first", 2)
            mp.add_timeout(2, osd)
            return
        end
    end
    decided = true
    if write_marker("complete") then mp.command("quit"); return end
    decided = false
end

local function abort()
    if decided or prompt_open then return end
    write_marker("abort")
    mp.command("quit")
end

local chain = nil
local prompt_pause = false
local function open_step(step)
    if not prompt_open then prompt_pause = mp.get_property_bool("pause", false) end
    mp.set_property_bool("pause", true)
    mp.osd_message("", 0)
    prompt_open = true
    set_bindings(false)
    input_mod.get(step)
end
local function close_to_next()
    local nxt = chain; chain = nil
    if nxt then
        mp.add_timeout(0, function() open_step(nxt) end)
    else
        prompt_open = false
        mp.set_property_bool("pause", prompt_pause)
        set_bindings(true)
        osd()
    end
end
local function note_step(spec, dir)
    local need = spec.require_note or spec.kind == "other"
    return {
        prompt = "note" .. (need and " (required)" or " (optional)") .. ":",
        keep_open = true,
        submit = function(text)
            text = text or ""
            if need and text:match("^%s*$") then
                input_mod.log_error("Other requires a description; enter text or Esc to cancel")
                return
            end
            local list = drafts[cur + 1].issues
            list[#list + 1] = { kind = spec.kind, direction = dir, note = text }
            dirty[cur + 1] = true
            chain = nil
            if input_mod.terminate then input_mod.terminate() end
        end,
        closed = function() close_to_next() end,
    }
end
local function dir_step(spec)
    local dirs = {}
    for i, d in ipairs(spec.directions or {}) do dirs[i] = tostring(d) end
    return {
        prompt = "direction [" .. tostring(spec.kind) .. "]:",
        items = dirs,
        submit = function(didx)
            local dir = (spec.directions or {})[didx]
            if dir then chain = note_step(spec, dir) end
        end,
        closed = function() close_to_next() end,
    }
end
local function ask_issue()
    if prompt_open or pending ~= nil or decided or not frame_ready or not visited[cur] then return end
    if not input_mod then mp.osd_message("mp.input unavailable; cannot add issue", 2); return end
    local items = {}
    for i, spec in ipairs(issues_spec) do items[i] = tostring(spec.label or spec.kind) end
    if #items == 0 then mp.osd_message("no issue categories", 2); return end
    open_step({
        prompt = "issue category:",
        items = items,
        submit = function(idx)
            local spec = issues_spec[idx]
            if spec then chain = dir_step(spec) end
        end,
        closed = function() close_to_next() end,
    })
end

mp.register_event("playback-restart", function()
    if playback_ready() then osd() end
end)

local function guard(fn) return function() if not prompt_open and pending == nil then fn() end end end
for i = 1, math.min(count, 9) do
    local idx = i - 1
    add_ours(tostring(i), "bright-c" .. i, guard(function() switch_to(idx, count) end))
end
add_ours("LEFT", "bright-left", guard(function() switch_to((cur - 1) % count, count) end))
add_ours("RIGHT", "bright-right", guard(function() switch_to((cur + 1) % count, count) end))
add_ours("a", "bright-usable", guard(function() save_verdict(cur + 1, "usable") end))
add_ours("r", "bright-reject", guard(function() save_verdict(cur + 1, "reject") end))
add_ours("u", "bright-uncertain", guard(function() save_verdict(cur + 1, "uncertain") end))
add_ours("s", "bright-skipped", guard(function() save_verdict(cur + 1, "skipped") end))
add_ours("i", "bright-issue", function() ask_issue() end)
add_ours("x", "bright-clear", guard(function()
    drafts[cur + 1] = { issues = {} }
    dirty[cur + 1] = true
    osd()
end))
add_ours("ENTER", "bright-finish", guard(finish))
add_ours("q", "bright-q", guard(abort))
add_ours("ESC", "bright-esc", guard(abort))
mp.register_script_message("bright-verdict", function(v, n)
    local idx = tonumber(n) or (cur + 1)
    if idx ~= cur + 1 then return end
    save_verdict(idx, v)
end)
mp.register_script_message("bright-side", function(n)
    n = tonumber(n); if n and n >= 1 and n <= count then switch_to(n - 1, count) end
end)
mp.register_script_message("bright-finish", function() finish() end)
