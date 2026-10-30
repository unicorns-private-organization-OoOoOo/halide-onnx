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
local started = mp.get_time()

local function show()
    mp.osd_message(string.format("%s  look %.1f (%d/%d)", session.shot_id, looks[cur + 1], cur + 1, count), 1.5)
end

local function set_level(n)
    if accepted or n < 0 or n >= count or n == cur then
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

local function accept()
    if accepted or pending ~= nil then
        return
    end
    accepted = true
    local out = io.open(session.result_path .. ".tmp", "w")
    out:write(utils.format_json({ chosen_index = cur, elapsed = mp.get_time() - started }))
    out:close()
    os.rename(session.result_path .. ".tmp", session.result_path)
    mp.command("quit")
end

local function abort()
    if accepted then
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

mp.register_script_message("slider-level", function(n) set_level(tonumber(n) - 1) end)
mp.register_script_message("slider-accept", accept)
mp.register_script_message("slider-abort", abort)
