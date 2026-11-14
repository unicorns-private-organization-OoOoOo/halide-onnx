local utils = require "mp.utils"

local session_path = os.getenv("PAIR_SESSION")
if not session_path then
    return
end
local fh = io.open(session_path, "r")
if not fh then
    mp.msg.error("pair: cannot read session " .. session_path)
    return
end
local session = utils.parse_json(fh:read("*a"))
fh:close()

local cur = session.start_index
local pending = nil
local decided = false
local started = mp.get_time()
local tags = {}
local order = { "skin", "whites", "blacks", "colour", "detail", "brightness", "artefacts" }

local function osd()
    local names = { skin = "skin", whites = "whites", blacks = "blacks", colour = "colour",
        detail = "detail", brightness = "brightness", artefacts = "artefacts" }
    local active = {}
    for _, t in ipairs(order) do
        if tags[t] then active[#active + 1] = names[t] end
    end
    local side = cur == 0 and "A" or "B"
    local tagstr = #active > 0 and ("  [" .. table.concat(active, ",") .. "]") or "  [no tags]"
    mp.osd_message(side .. tagstr, 2)
end

local function set_side(n)
    if decided or n == cur then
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

local function toggle(n)
    if decided then
        return
    end
    local key = order[n]
    tags[key] = not tags[key] and true or nil
    osd()
end

local function decide(pick, strength)
    if decided or pending ~= nil then
        return
    end
    decided = true
    local active = {}
    for _, t in ipairs(order) do
        if tags[t] then active[#active + 1] = t end
    end
    local out = io.open(session.result_path .. ".tmp", "w")
    out:write(utils.format_json({ pick = pick, strength = strength,
        tags = active, elapsed = mp.get_time() - started }))
    out:close()
    os.rename(session.result_path .. ".tmp", session.result_path)
    mp.command("quit")
end

local function abort()
    if decided then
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
    osd()
end)

mp.add_forced_key_binding("TAB", "pair-toggle", function() set_side(1 - cur) end)
mp.add_forced_key_binding("1", "pair-side-1", function() set_side(0) end)
mp.add_forced_key_binding("2", "pair-side-2", function() set_side(1) end)
mp.add_forced_key_binding("a", "pair-pick-a", function() decide("A", "clear") end)
mp.add_forced_key_binding("b", "pair-pick-b", function() decide("B", "clear") end)
mp.add_forced_key_binding("A", "pair-slight-a", function() decide("A", "slight") end)
mp.add_forced_key_binding("B", "pair-slight-b", function() decide("B", "slight") end)
mp.add_forced_key_binding("s", "pair-same", function() decide("same", "clear") end)
mp.add_forced_key_binding("x", "pair-skip", function() decide("skip", "clear") end)
mp.add_forced_key_binding("k", "pair-tag-k", function() toggle(1) end)
mp.add_forced_key_binding("w", "pair-tag-w", function() toggle(2) end)
mp.add_forced_key_binding("l", "pair-tag-l", function() toggle(3) end)
mp.add_forced_key_binding("c", "pair-tag-c", function() toggle(4) end)
mp.add_forced_key_binding("d", "pair-tag-d", function() toggle(5) end)
mp.add_forced_key_binding("h", "pair-tag-h", function() toggle(6) end)
mp.add_forced_key_binding("r", "pair-tag-r", function() toggle(7) end)
mp.add_forced_key_binding("q", "pair-abort-q", abort)
mp.add_forced_key_binding("Q", "pair-abort-Q", abort)
mp.add_forced_key_binding("ESC", "pair-abort-esc", abort)

mp.register_script_message("pair-side", function(n) set_side(tonumber(n) - 1) end)
mp.register_script_message("pair-pick", function(p) decide(p, "clear") end)
