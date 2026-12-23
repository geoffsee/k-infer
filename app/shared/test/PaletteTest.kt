package org.gsio.kkt

import androidx.compose.ui.graphics.Color
import kotlin.test.Test
import kotlin.test.assertEquals

class PaletteTest {
    @Test
    fun paletteLookup() {
        assertEquals(11, palettes.map { it.name.lowercase() }.distinct().size)
        assertEquals(Color(0xFF282A36), paletteByName("dracula").bgPrimary)
        assertEquals("Rosé Pine", paletteByName("ROSÉ PINE").name)
        assertEquals("Studio", paletteByName("unknown").name)
        assertEquals("Studio", paletteByName(null).name)
    }
}
