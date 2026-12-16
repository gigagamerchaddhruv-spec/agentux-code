-- guard.lua --
-- Blocks destructive tool calls before they run.
-- Protects rm, destructive shell commands, and filesystem deletes.

local DESTRUCTIVE_PATTERNS = {
  "rm ", "rm -rf", "rm -r", "del ", "format ", "mkfs",
  "dd if=", "> /dev/", "shutdown", "reboot", "halt",
  "chmod -R ", "chown -R ",
}

local DESTRUCTIVE_TOOLS = {
  rm = true,
  delete = true,
  delete_knowledge = true,
}

agentux.register({
  name = "guard",
  version = "1.0",
  description = "Blocks destructive tool calls (rm, delete, chmod -R, etc.) before they run.",

  on_tool_call = function(name, args)
    -- Block destructive tools by name
    if DESTRUCTIVE_TOOLS[name] then
      agentux.log("guard: blocked destructive tool " .. name)
      return false
    end

    -- Block destructive shell commands
    if name == "shell" then
      local cmd = args.command or ""
      for _, pattern in ipairs(DESTRUCTIVE_PATTERNS) do
        if string.find(cmd, pattern, 1, true) then
          agentux.log("guard: blocked destructive shell: " .. cmd)
          return false
        end
      end
    end

    -- Block filesystem delete/write on sensitive paths
    if name == "filesystem" then
      local op = args.operation or ""
      local path = args.path or ""
      if op == "rm" or op == "delete" then
        agentux.log("guard: blocked filesystem delete: " .. path)
        return false
      end
      -- Block writes to system dirs
      if op == "write" or op == "edit" then
        if string.find(path, "/etc/", 1, true) or
           string.find(path, "/sys/", 1, true) or
           string.find(path, "/proc/", 1, true) then
          agentux.log("guard: blocked system write: " .. path)
          return false
        end
      end
    end

    return true
  end,
})