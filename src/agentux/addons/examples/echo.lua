-- echo.lua --
-- Echoes prompts back before the model sees them. Useful for debugging addon chaining.

agentux.register({
  name = "echo",
  version = "1.0",
  description = "Echoes prompts back for debugging addon chaining.",

  on_prompt = function(p)
    agentux.log("echo: prompt = " .. p)
    return p
  end,

  on_answer = function(a)
    agentux.log("echo: answer = " .. a)
    return a
  end,
})