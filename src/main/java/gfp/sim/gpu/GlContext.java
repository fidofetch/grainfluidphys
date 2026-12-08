package gfp.sim.gpu;

import org.lwjgl.glfw.GLFWErrorCallback;
import org.lwjgl.opengl.GL;

import static org.lwjgl.glfw.GLFW.*;
import static org.lwjgl.opengl.GL11C.*;

/** A hidden window with an OpenGL 4.5 core context, for running the GPU solver without the viewer. */
public final class GlContext implements AutoCloseable {
    private final long window;
    public final String renderer;

    public GlContext() {
        GLFWErrorCallback.createPrint(System.err).set();
        if (!glfwInit()) throw new IllegalStateException("GLFW init failed");
        glfwDefaultWindowHints();
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        window = glfwCreateWindow(64, 64, "gfp-compute", 0, 0);
        if (window == 0) throw new IllegalStateException("could not create an OpenGL 4.5 context");
        glfwMakeContextCurrent(window);
        GL.createCapabilities();
        renderer = glGetString(GL_RENDERER) + " / " + glGetString(GL_VERSION);
    }

    @Override public void close() {
        glfwDestroyWindow(window);
        glfwTerminate();
    }
}
