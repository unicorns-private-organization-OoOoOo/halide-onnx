local utils = require "mp.utils"

local session_path = os.getenv("SLIDER_GRID_SESSION")
if not session_path then
    return
end
local fh = io.open(session_path, "r")
if not fh then
    mp.msg.error("slider grid: cannot read session " .. session_path)
    return
end
local session = utils.parse_json(fh:read("*a"))
fh:close()

local colours, whites = session.sizes[1], session.sizes[2]
local colour, white = session.start[1], session.start[2]
local marks = { seen_before = false, no_white_difference = false }
local pending, done = nil, false
local started = mp.get_time()

local function bar(position, size)
    return string.rep("■", position + 1) .. string.rep("□", size - position - 1)
end

local function show()
    local notes = {}
    if marks.seen_before then notes[#notes + 1] = "seen before" end
    if marks.no_white_difference then notes[#notes + 1] = "no white difference" end
    local suffix = #notes > 0 and ("   [" .. table.concat(notes, ", ") .. "]") or ""
    mp.osd_message(string.format("%s   colour %s   white %s%s", session.shot_id, bar(colour, colours),
        bar(white, whites), suffix), 2)
end

local function move(dc, dw)
    local c, w = colour + dc, white + dw
    if done or c < 0 or c >= colours or w < 0 or w >= whites then
        return
    end
    if pending == nil then
        pending = { time = mp.get_property_number("time-pos", 0), pause = mp.get_property_bool("pause", false) }
    end
    colour, white = c, w
    mp.set_property_bool("pause", true)
    mp.set_property_number("playlist-pos", colour * whites + white)
end

local function toggle(name)
    if not done then
        marks[name] = not marks[name]
        show()
    end
end

local function accept()
    if done or pending ~= nil then
        return
    end
    done = true
    local out = io.open(session.result_path .. ".tmp", "w")
    out:write(utils.format_json({ colour_index = colour, white_index = white, elapsed = mp.get_time() - started,
        seen_before = marks.seen_before, no_white_difference = marks.no_white_difference }))
    out:close()
    os.rename(session.result_path .. ".tmp", session.result_path)
    mp.command("quit")
end

mp.register_event("file-loaded", function()
    if pending ~= nil then
        local p = pending
        pending = nil
        mp.commandv("seek", tostring(p.time), "absolute+exact")
        mp.set_property_bool("pause", p.pause)
    end
    show()
end)

mp.add_forced_key_binding("LEFT", "grid-less-colour", function() move(-1, 0) end, { repeatable = false })
mp.add_forced_key_binding("RIGHT", "grid-more-colour", function() move(1, 0) end, { repeatable = false })
mp.add_forced_key_binding("UP", "grid-more-white", function() move(0, 1) end, { repeatable = false })
mp.add_forced_key_binding("DOWN", "grid-less-white", function() move(0, -1) end, { repeatable = false })
for _, key in ipairs({ "ENTER", "KP_ENTER", "SPACE" }) do
    mp.add_forced_key_binding(key, "grid-accept-" .. key, accept)
end
for _, key in ipairs({ "r", "R" }) do
    mp.add_forced_key_binding(key, "grid-seen-" .. key, function() toggle("seen_before") end)
end
for _, key in ipairs({ "n", "N" }) do
    mp.add_forced_key_binding(key, "grid-white-" .. key, function() toggle("no_white_difference") end)
end
for _, key in ipairs({ "q", "Q", "ESC" }) do
    mp.add_forced_key_binding(key, "grid-stop-" .. key, function() mp.command("quit") end)
end

mp.register_script_message("grid-move", function(dc, dw) move(tonumber(dc), tonumber(dw)) end)
mp.register_script_message("grid-toggle", toggle)
mp.register_script_message("grid-accept", accept)
