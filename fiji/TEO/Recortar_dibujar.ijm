// Dibuja a mano la region de cada imagen, en XY y/o en XZ. No toca las imagenes: guarda las regiones en regiones.csv.
// Cada imagen empieza con la region de la anterior. Si paras, al repetirla sigue por la primera que falta.
// Despues: Recortar_aplicar.
#@ File (label="Carpeta de imagenes", style="directory") entrada
#@ File (label="Guardar regiones.csv en", style="directory") salida
#@ String (label="Dibujar solo en las que contienen (p. ej. _nucleos)", value="") contiene
#@ Integer (label="Canal", value=1, min=1) canal
#@ String (label="Dibujar en", choices={"XY y XZ", "XY", "XZ"}) vistas
#@ String (label="Borrar lo que queda", choices={"fuera", "dentro"}) borrar

L = imagenes(entrada, contiene);
sufijo = replace(contiene, ".tif", "");
File.makeDirectory(salida);
f = salida + "/regiones.csv";
hecho = "";
if (File.exists(f)) hecho = File.openAsString(f); else File.append("imagen,vista,borrar,puntos", f);
V = newArray("XY", "XZ");
for (v = 0; v < 2; v++) {
	if (indexOf(vistas, V[v]) < 0) continue;
	xs = newArray(0); ys = newArray(0);
	for (i = 0; i < L.length; i++) {
		clave = File.getNameWithoutExtension(L[i]);
		if (lengthOf(sufijo) > 0 && endsWith(clave, sufijo)) clave = substring(clave, 0, lengthOf(clave) - lengthOf(sufijo));   // vale para todos los canales
		if (indexOf(hecho, "\n" + clave + "," + V[v] + ",") >= 0) continue;
		setBatchMode(true);
		open(entrada + "/" + L[i]);
		proyectar(V[v], canal, "Max Intensity");
		run("Enhance Contrast", "saturated=0.35");
		setBatchMode("exit and display");
		setTool("polygon");
		if (xs.length > 0) makeSelection("polygon", xs, ys);
		do {
			waitForUser(V[v] + ", " + (i + 1) + " de " + L.length, clave + "\nDibuja la region y pulsa OK. Se borrara lo de " + borrar + ".");
		} while (selectionType() < 0 || selectionType() > 4);
		getSelectionCoordinates(xs, ys);
		p = "";
		for (k = 0; k < xs.length; k++) p = p + " " + xs[k] + " " + ys[k];
		File.append(clave + "," + V[v] + "," + borrar + "," + String.trim(p), f);
		close();
	}
}
print("Hecho. Recortar_dibujar: regiones guardadas en " + f);

function imagenes(carpeta, texto) {
	F = Array.sort(getFileList(carpeta));
	L = newArray(0);
	for (i = 0; i < F.length; i++) {
		m = toLowerCase(F[i]);
		if ((endsWith(m, ".tif") || endsWith(m, ".tiff")) && !startsWith(m, "proyeccion_") && (lengthOf(texto) == 0 || indexOf(F[i], texto) >= 0)) L = Array.concat(L, F[i]);
	}
	if (L.length == 0) exit("No hay ningun TIFF que analizar en " + carpeta);
	return L;
}

// Cambia la imagen activa por su proyeccion. En XZ, cada fila es un plano: sin interpolar.
function proyectar(vista, canal, metodo) {
	a = getImageID();
	Stack.getDimensions(w, h, nc, nz, nt);
	if (nc * nt > 1) {
		if (canal > nc) exit(getTitle() + " tiene " + nc + " canales");
		op = "title=uno duplicate";
		if (nc > 1) op = op + " channels=" + canal;
		if (nt > 1) op = op + " frames=1";
		run("Duplicate...", op);
		b = getImageID(); selectImage(a); close(); selectImage(b); a = b;
	}
	run("Properties...", "unit=pixel pixel_width=1 pixel_height=1 voxel_depth=1");
	if (vista == "XZ") {
		run("Reslice [/]...", "output=1 start=Top avoid");
		b = getImageID(); selectImage(a); close(); selectImage(b); a = b;
	}
	if (nSlices > 1) {
		run("Z Project...", "projection=[" + metodo + "]");
		b = getImageID(); selectImage(a); close(); selectImage(b);
	}
}
