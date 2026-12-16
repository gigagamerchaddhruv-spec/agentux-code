-- prefix.lua --
-- Adds a prefix to prompts and a suffix to answers.
-- Useful for branding or context tagging (e.g. "[work]", "[project:foo]").

local PREFIX = os.getenv("AGENTUX_PREFIX") or "[agentux]"

agentux.register({
  name = "prefixer",
  version = "1.0",
  description = "Prepends a prefix to every user prompt and appends a suffix to answers.",

  on_prompt = function(p)
    return PREFIX .. " " .. p
  end,

  on_answer = function(a)
    return a .. "\n\n--" .. PREFIX
  end,
})