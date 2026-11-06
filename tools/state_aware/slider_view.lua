local utils = require "mp.utils"

local session_path = os.getenv("SLIDER_SESSION")
if not session_path then
    return
end
local fh = io.open(session_path, "r")
if not fh then
    mp.msg.error("slider: cannot read session " .. session_path)
    return
end
local session = utils.parse_json(fh:read("*a"))
fh:close()

local looks = session.looks
local count = #looks
local cur = session.start_index
local pending = nil
local accepted = false
local marking = false
local chosen = nil
local pick_elapsed = nil
local marks = {}
local started = mp.get_time()
local reasons = session.reasons or {}

local function tags(level)
    local list = {}
    for _, r in ipairs(reasons) do
        if marks[level] and marks[level][r.name] then
            list[#list + 1] = r.name
        end
    end
    return #list > 0 and table.concat(list, ",") or "ok"
end

local function show()
    if marking then
        mp.osd_message(string.format("MARK  look %.1f (%d/%d): %s   [Enter: done]", looks[cur + 1], cur + 1, count,
            tags(cur)), 3)
    else
        mp.osd_message(string.format("%s  look %.1f (%d/%d)", session.shot_id, looks[cur + 1], cur + 1, count), 1.5)
    end
end

local function set_level(n)
    if (accepted and not marking) or n < 0 or n >= count or n == cur then
        return
    end
    if pending == nil then
        pending = {
            time = mp.get_property_number("time-pos", 0),
            pause = mp.get_property_bool("pause", false),
        }
    end
    cur = n
    mp.set_property_bool("pause", true)
    mp.set_property_number("playlist-pos", n)
end

local function finish()
    accepted = true
    local out_marks = {}
    for level, set in pairs(marks) do
        local list = {}
        for name, on in pairs(set) do
            if on then list[#list + 1] = name end
        end
        if #list > 0 then
            table.sort(list)
            out_marks[tostring(level)] = list
        end
    end
    local out = io.open(session.result_path .. ".tmp", "w")
    out:write(utils.format_json({ chosen_index = chosen, elapsed = pick_elapsed,
        marking_elapsed = mp.get_time() - started - pick_elapsed, marks = out_marks }))
    out:close()
    os.rename(session.result_path .. ".tmp", session.result_path)
    mp.command("quit")
end

local function accept()
    if pending ~= nil then
        return
    end
    if marking then
        marking = false
        finish()
    elseif not accepted then
        accepted = true
        chosen = cur
        pick_elapsed = mp.get_time() - started
        if #reasons > 0 then
            marking = true
            show()
        else
            finish()
        end
    end
end

local function toggle(name)
    if not marking then
        return
    end
    marks[cur] = marks[cur] or {}
    marks[cur][name] = not marks[cur][name]
    show()
end

local function abort()
    if accepted and not marking then
        return
    end
    mp.command("quit")
end

mp.register_event("file-loaded", function()
    if pending ~= nil then
        local p = pending
        pending = nil
        mp.commandv("seek", tostring(p.time), "absolute+exact")
        mp.set_property_bool("pause", p.pause)
    else
        cur = mp.get_property_number("playlist-pos", cur)
    end
    show()
end)

for i = 1, count do
    mp.add_forced_key_binding(tostring(i), "slider-level-" .. i, function() set_level(i - 1) end)
end
mp.add_forced_key_binding("LEFT", "slider-left", function() set_level(cur - 1) end, { repeatable = false })
mp.add_forced_key_binding("RIGHT", "slider-right", function() set_level(cur + 1) end, { repeatable = false })
mp.add_forced_key_binding("ENTER", "slider-accept-enter", accept)
mp.add_forced_key_binding("KP_ENTER", "slider-accept-kpenter", accept)
mp.add_forced_key_binding("SPACE", "slider-accept-space", accept)
mp.add_forced_key_binding("q", "slider-abort-q", abort)
mp.add_forced_key_binding("Q", "slider-abort-Q", abort)
mp.add_forced_key_binding("ESC", "slider-abort-esc", abort)
for _, r in ipairs(reasons) do
    mp.add_forced_key_binding(r.key, "slider-mark-" .. r.name, function() toggle(r.name) end)
end

mp.register_script_message("slider-level", function(n) set_level(tonumber(n) - 1) end)
mp.register_script_message("slider-accept", accept)
mp.register_script_message("slider-abort", abort)
mp.register_script_message("slider-mark", toggle)
