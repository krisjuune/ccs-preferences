Qualtrics.SurveyEngine.addOnload(function()
{
	/*Place your JavaScript here to run when the page loads*/
	// Set number of choices
	var numChoice = 6;

	var locationArray, reasonArray, sourceArray, purposeArray, costArray, engageArray, industryArray;

	// For translations
    var language = Qualtrics.SurveyEngine.getEmbeddedData("Q_Language");
	if (language === "FR") {
    locationArray = ["votre commune", "votre canton", "autres cantons", "autres pays"];
    reasonArray = ["a un coût inférieur à d'autres lieux", "est éloigné des zones habitées", "est proche de la source d'émission"];
    sourceArray = ["de Suisse", "d’autres pays"];
    purposeArray = ["de réduire les émissions de dioxyde de carbone en Suisse", "de stocker les émissions pour générer un profit"];
    costArray = ["les industries polluantes", "tout le monde"];
    engageArray = [
        "recevoir uniquement des informations sur les impacts du projet, mais ne pas participer activement à la prise de décision",
        "voter sur la décision d'approuver ou de rejeter le projet de stockage",
        "être consulté pour contribuer à la conception du projet de stockage"];
	industryArray = ["centrale électrique au gaz","cimenterie, aciérie ou aluminerie","usine d'incinération des déchets"]
} else if (language === "DE") {
    locationArray = ["ihrer Gemeinde", "ihrem Kanton","einem anderen Kanton", "anderen Ländern"];
    reasonArray = ["geringere Kosten als andere Standorte verursacht","von dicht besiedelten Gebieten entfernt liegt","in der Nähe der Emissionsquelle liegt"];
    sourceArray = ["der Schweiz","anderen Ländern"];
    purposeArray = ["die Reduzierung der Emissionen in der Schweiz","die Speicherung von Emissionen zu Profitzwecken"];
    costArray = ["die verschmutzenden Industrie","die Allgemeinheit"];
    engageArray = ["nur Informationen über die Auswirkungen des Projekts erhalten, aber nicht aktiv an der Entscheidungsfindung teilnehmen können","über die Genehmigung oder Ablehnung des Speicherprojekts abstimmen","konsultiert, um die Gestaltung des Speicherprojekts mitzubestimmen."];
	industryArray = ["Gasbefeuerten Kraftwerken","Zement-, Stahl- oder Aluminiumwerken","Müllverbrennungsanlagen"]
} else {
    // Default (English)
    locationArray = ["your municipality", "your canton", "other cantons", "other countries"];
    reasonArray = ["has lower cost than other locations", "is distant from populated areas", "is close to the emission source"];
    sourceArray = ["Switzerland", "other countries"];
    purposeArray = ["reducing Switzerland emissions", "storing emissions for profit"];
    costArray = ["polluting industry", "taxpayers"];
    engageArray = [
        "only receive information about the project impacts, but cannot actively participate in decision-making",
        "vote on the decision to approve or reject the storage project",
        "be consulted to help shape the storage project’s design"];
	industryArray = ["gas-fired power plant","cement,steel,or aluminum plant","waste-incineration plant"]
}
	
	
// Fisher-Yates shuffle function
function shuffle(array) {
    for (var i = array.length - 1; i > 0; i--) {
        var j = Math.floor(Math.random() * (i + 1));
        var temp = array[i];
        array[i] = array[j];
        array[j] = temp;
    }
    return array;
}
	
// Randomly assign sourceArray or purposeArray for each choice
var sourceOrpurpose = Math.random() < 0.5 ? sourceArray : purposeArray;

// set language sourceOrPurposeName
var sourceOrpurposeName;

if (language === "DE") {  
    sourceOrpurposeName = (sourceOrpurpose === sourceArray) 
        ? "Das gespeicherte Kohlendioxid stammt aus" 
        : "Der Zweck des Kohlendioxid-Speicherprojekts ist";
} else if (language === "FR") { 
    sourceOrpurposeName = (sourceOrpurpose === sourceArray) 
        ? "Le dioxyde de carbone stocké proviendra" 
        : "L’objectif du projet de stockage du dioxyde de carbone est";
} else {  
    sourceOrpurposeName = (sourceOrpurpose === sourceArray) 
        ? "The carbon dioxide stored will come from" 
        : "The purpose of carbon dioxide storage project is";
}

var tempOrder = shuffle([3, 4, 5, 6]); 


var randomPos = Math.floor(Math.random() * (tempOrder.length + 1));
tempOrder.splice(randomPos, 0, 1);  
tempOrder.splice(tempOrder.indexOf(1) + 1, 0, 2); 

var attribOrder = tempOrder;


// Attribute names
var attribNames;
	if (language === "FR") {
    attribNames = [
        'Le dioxyde de carbone est stocké dans', 
        'Cet endroit a été choisi parce qu’il', 
        sourceOrpurposeName, 
        'Les frais de stockage seront à la charge de', 
        'Dans les décisions concernant les projets de stockage, vous allez',
		'Le CSC est appliqué aux'
    ];
} else if (language === "DE") {
    attribNames = [
        'Das Kohlendioxid wird gespeichert in', 
        'Dieser Standort wurde gewählt, weil er', 
        sourceOrpurposeName, 
        'Die Kosten für die Lagerung trägt', 
        'Bei Entscheidungen über Speicherprojekte werden Sie',
		'CCS wird angewendet bei'
    ];
} else {
    // Default (English)
    attribNames = [
        'The carbon dioxide is stored in', 
        'This location was chosen because it', 
        sourceOrpurposeName, 
        'The cost of storage will be borne by', 
        'In decisions about storage projects, you will',
		'CCS is applied to'
    ];
}


// Store the first choice for later reuse
var firstChoice = { s1: [], s2: [] };

// Prepare the attributes for each loop iteration
for (var i = 1; i <= numChoice; i++) {
    var s1 = [];
    var s2 = [];

    if (i === 6) {
        // Repeat the first choice but swap plan1 and plan2
        s1 = [...firstChoice.s2];
        s2 = [...firstChoice.s1];
    } else {
        // Randomly draw attributes for Plan 1
        s1[0] = shuffle(locationArray)[0];
        s1[1] = shuffle(reasonArray)[0];
        s1[2] = shuffle(sourceOrpurpose)[0];
        s1[3] = shuffle(costArray)[0];
        s1[4] = shuffle(engageArray)[0];
        s1[5] = shuffle(industryArray)[0];

        // Randomly draw attributes for Plan 2 (no uniqueness requirement)
        s2[0] = shuffle(locationArray)[0];
        s2[1] = shuffle(reasonArray)[0];
        s2[2] = shuffle(sourceOrpurpose)[0];
        s2[3] = shuffle(costArray)[0];
        s2[4] = shuffle(engageArray)[0];
        s2[5] = shuffle(industryArray)[0];

        // Save the first choice
        if (i === 1) {
            firstChoice.s1 = [...s1];
            firstChoice.s2 = [...s2];
        }
    }


    // Set the attributes for each loop iteration
    for (var j = 0; j < attribOrder.length; j++) {
        var index = attribOrder[j] - 1;
        Qualtrics.SurveyEngine.setEmbeddedData('c' + i + '_atr' + (j + 1) + '_name', attribNames[index]);
        Qualtrics.SurveyEngine.setEmbeddedData('c' + i + '_atr' + (j + 1) + '_p1', s1[index]);
        Qualtrics.SurveyEngine.setEmbeddedData('c' + i + '_atr' + (j + 1) + '_p2', s2[index]);
        Qualtrics.SurveyEngine.setEmbeddedData("round" + i, i);
    }
}

});